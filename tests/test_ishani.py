'''Persona, group, command-center and dashboard integration tests.'''

import asyncio
import json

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


async def test_canonical_instruction_supersedes_personal_language_toggle(db):
    '''When the single instruction box is set, its language rules are
    canonical and the legacy personal Hinglish toggle must not add a
    conflicting "reply in Hinglish" line to the prompt.'''
    persona = PersonaStore(db)
    await persona.save_personal({
        'use_hinglish': True, 'natural_hinglish': True})
    await persona.save_persona({
        'language': 'Hinglish',
        'instruction_text': (
            '## Persona\nFollow the user language rules.\n\n'
            '## Speaking Style Rules\n'
            'User English me likhe to English-heavy short reply do; '
            'Hindi/Hinglish me likhe to friendly Hinglish me reply karo.'),
    })
    block = await persona.prompt_block(scope='private')
    assert 'English-heavy short reply' in block
    assert 'Reply naturally in Hinglish when the user does.' not in block
    # Legacy toggle still applies when no canonical instruction exists.
    await persona.save_persona({'instruction_text': ''})
    legacy = await persona.prompt_block(scope='private')
    assert 'Reply naturally in Hinglish when the user does.' in legacy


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


async def test_quality_strips_markdown_formatting(db):
    # strip_markdown_tables only removes table rows + headings; **bold**
    # and *italic* stay so Telegram renders real formatting.
    persona = PersonaStore(db)
    out = await persona.apply_quality(
        '**₹300** deposit aur `6%` bonus\n## Plan\n- **bold** line')
    assert out == '**₹300** deposit aur `6%` bonus\nPlan\n- **bold** line'
    await persona.save_behaviour(
        {'quality': {'strip_markdown_tables': False}})
    assert await persona.apply_quality('**₹300**') == '**₹300**'


async def test_instruction_page_sections_control_prompt_and_greeting(db):
    '''Single instruction page: 8 sections render into the prompt
    (guardrails last/overriding) and Greeting is the DM-welcome fallback.'''
    persona = PersonaStore(db)
    await persona.save_persona({'instruction_sections': {
        'greeting': 'Hii {name}! Main Sharvari, Spurs Live se 😊',
        'persona': 'Sharvari, friendly live agent.',
        'guardrails': 'Never invent office or registration details.',
        'bogus_key': 'must be dropped',
    }})
    block = await persona.prompt_block()
    assert '# Instruction page (single control document)' in block
    assert '## Greeting' in block and 'Hii {name}!' in block
    assert '## Persona' in block and 'friendly live agent' in block
    assert '## Guardrails' in block and 'Never invent office' in block
    assert 'must be dropped' not in block
    # guardrails render after persona (override order)
    assert block.index('## Guardrails') > block.index('## Persona')
    saved = await persona.get_persona()
    assert 'bogus_key' not in (saved.get('instruction_sections') or {})
    assert saved['instruction_sections']['speaking_style'] == ''
    welcome = await persona.render_message('dm_welcome', name='Rohan')
    assert welcome == 'Hii Rohan! Main Sharvari, Spurs Live se 😊'


async def test_single_instruction_text_is_canonical_prompt(db):
    '''One-box UI: instruction_text is normalised into fixed semantic
    sections, syncs master_prompt + instruction_sections, composes from
    legacy fields when unset, and Guardrails render last with priority.'''
    from sirchatalot.persona import (GUARDRAILS_PRIORITY_RULE,
                                     compose_instruction_text,
                                     normalize_instruction_text)
    persona = PersonaStore(db)
    await persona.save_persona({
        'master_prompt': 'Legacy master line.',
        'instruction_sections': {'facts': 'Legacy facts line.',
                                 'guardrails': 'Legacy guardrail line.'},
    })
    composed = compose_instruction_text(await persona.get_persona())
    assert 'Legacy master line.' in composed
    assert '## Facts' in composed and 'Legacy facts line.' in composed
    assert '## Guardrails' in composed and 'Legacy guardrail line.' in composed
    assert GUARDRAILS_PRIORITY_RULE in composed

    # Free-form input gets folded into the fixed section structure: Persona
    # first, Guardrails last with the explicit precedence rule.
    await persona.save_persona({'instruction_text': 'ONE BOX PROMPT v1'})
    saved = await persona.get_persona()
    expected = normalize_instruction_text('ONE BOX PROMPT v1')
    assert saved['instruction_text'] == expected
    assert saved['instruction_text'].startswith('## Persona\nONE BOX PROMPT v1')
    assert '## Guardrails\n' + GUARDRAILS_PRIORITY_RULE in saved['instruction_text']
    assert saved['master_prompt'] == expected
    assert saved['instruction_sections']['persona'] == 'ONE BOX PROMPT v1'
    assert GUARDRAILS_PRIORITY_RULE in saved['instruction_sections']['guardrails']
    block = await persona.prompt_block()
    assert block.count('ONE BOX PROMPT v1') == 1
    assert '# Instruction page (single control document)' not in block
    # Guardrails render at the very end with the priority rule, after the
    # persona, behaviour and everything else.
    guardrail_at = block.rindex('## Guardrails')
    assert guardrail_at > block.index('# Behaviour')
    assert block.rindex('ONE BOX PROMPT v1') < guardrail_at
    assert block.count(GUARDRAILS_PRIORITY_RULE) == 1

    # Explicit clear removes legacy sections too, so old instructions don't
    # silently reappear in the prompt.
    await persona.save_persona({'instruction_text': ''})
    cleared = await persona.get_persona()
    assert cleared['instruction_text'] == ''
    assert cleared['master_prompt'] == ''
    assert not any((cleared.get('instruction_sections') or {}).values())


async def test_instruction_text_fixed_sections_order_aliases_and_greeting(db):
    '''Headings are normalised to canonical order; unknown headings stay as
    content; free-form preamble is not lost; Greeting drives DM welcome.'''
    from sirchatalot.persona import GUARDRAILS_PRIORITY_RULE, parse_instruction_sections
    persona = PersonaStore(db)
    raw = '''Preamble line for persona.
## guardrails
Never invent proof.
## Facts
Minimum deposit ₹300.
## Persona
Main Sharvari hoon.
## Greeting
Namaste {name}! Main Sharvari. 😊
## Custom Notes
Keep this custom detail.
'''
    await persona.save_persona({'instruction_text': raw})
    saved = await persona.get_persona()
    doc = saved['instruction_text']
    # canonical display order regardless of input order
    titles = ['## Greeting', '## Persona', '## Facts', '## Guardrails']
    positions = [doc.index(t) for t in titles]
    assert positions == sorted(positions)
    assert 'Preamble line for persona.' in saved['instruction_sections']['persona']
    assert 'Main Sharvari hoon.' in saved['instruction_sections']['persona']
    # unknown headings stay inside the current section as ordinary content
    assert 'Keep this custom detail.' in saved['instruction_sections']['greeting']
    assert 'Unknown heading' not in saved['instruction_sections']
    assert saved['instruction_sections']['facts'] == 'Minimum deposit ₹300.'
    assert GUARDRAILS_PRIORITY_RULE in saved['instruction_sections']['guardrails']
    # parsed sections ignore unknown headings as sections
    parsed = parse_instruction_sections(raw)
    assert 'Keep this custom detail.' in parsed['greeting']
    assert set(parsed) == set(saved['instruction_sections'])
    # Greeting from the single box is used as the DM-welcome fallback
    assert await persona.render_message('dm_welcome', name='Rohan') == \
        'Namaste Rohan! Main Sharvari. 😊'


async def test_canonical_instruction_supersedes_legacy_prompt_overrides(db):
    '''Single instruction box controls every surface: legacy system prompts,
    styles, fallback, keyword replies and welcome templates are ignored
    while instruction_text is set; Guardrails still render last.'''
    from sirchatalot.persona import GUARDRAILS_PRIORITY_RULE
    from tests.test_agent import text_result
    persona = PersonaStore(db)
    await persona.save_persona({
        'name': 'Sharvari',
        'system_prompts': {'private': 'LEGACY PRIVATE PROMPT',
                           'group': 'LEGACY GROUP PROMPT'},
        'styles': {'Old': {'description': 'Old',
                           'system_message': 'LEGACY STYLE PROMPT'}},
        'fallback': 'LEGACY FALLBACK LINE',
        'keyword_responses': {'ping': 'LEGACY KEYWORD REPLY'},
        'prewritten_messages': {'welcome': ['LEGACY WELCOME'],
                                'left': ['LEGACY LEFT'],
                                'dm_welcome': ['LEGACY DM WELCOME']},
    })
    await persona.save_personal({'first_dm_welcome': 'LEGACY FIRST DM'})
    await persona.save_persona({'instruction_text': (
        '## Greeting\n'
        'Namaste {name}! CANONICAL GREETING 😊\n\n'
        '## Persona\n'
        'CANONICAL PERSONA RULE: Sharvari, short Hinglish replies.\n\n'
        '## Guardrails\n'
        'CANONICAL GUARDRAIL: never invent proof.\n')})
    block = await persona.prompt_block(scope='private', style_name='Old')
    assert 'CANONICAL PERSONA RULE' in block
    assert 'CANONICAL GREETING' in block
    assert 'LEGACY PRIVATE PROMPT' not in block
    assert 'LEGACY STYLE PROMPT' not in block
    assert 'LEGACY FALLBACK LINE' not in block
    assert block.rindex('## Guardrails') > block.index('CANONICAL PERSONA RULE')
    assert block.count(GUARDRAILS_PRIORITY_RULE) == 1
    group_block = await persona.prompt_block(
        scope='group:-100999', group={'group_mode': 'all_except_admins'},
        style_name='Old')
    assert 'LEGACY GROUP PROMPT' not in group_block
    assert 'CANONICAL PERSONA RULE' in group_block
    assert 'Reply mode: all_except_admins.' in group_block
    assert await persona.keyword_reply('ping') is None
    assert await persona.render_message('dm_welcome', name='Rohan') == \
        'Namaste Rohan! CANONICAL GREETING 😊'
    assert await persona.render_message('welcome', name='Rohan') == \
        'Namaste Rohan! CANONICAL GREETING 😊'

    # Keyword fast-path must not bypass the canonical instruction.
    manager, registry = make_manager(
        db, [text_result('MODEL ANSWER')], persona=persona)
    outcome = await manager.process_text(4242, 'ping')
    assert outcome.text == 'MODEL ANSWER'
    system = registry.engines['primary'].calls[0]['messages'][0]['content']
    assert 'LEGACY PRIVATE PROMPT' not in system
    assert 'CANONICAL PERSONA RULE' in system


async def test_legacy_prompt_fields_still_work_without_instruction_text(db):
    '''Backward compatibility: when the single box is empty, legacy fields
    keep driving prompt, welcome and keyword replies as before.'''
    persona = PersonaStore(db)
    await persona.save_persona({
        'master_prompt': 'LEGACY MASTER WORKING',
        'system_prompts': {'private': 'LEGACY PRIVATE WORKING'},
        'styles': {'Old': {'system_message': 'LEGACY STYLE WORKING'}},
        'fallback': 'LEGACY FALLBACK WORKING',
        'keyword_responses': {'ping': 'LEGACY KEYWORD WORKING'},
        'prewritten_messages': {'dm_welcome': ['LEGACY DM WORKING']},
    })
    block = await persona.prompt_block(scope='private', style_name='Old')
    assert 'LEGACY MASTER WORKING' in block
    assert 'LEGACY PRIVATE WORKING' in block
    assert 'LEGACY STYLE WORKING' in block
    assert 'LEGACY FALLBACK WORKING' in block
    assert await persona.keyword_reply('ping') == 'LEGACY KEYWORD WORKING'
    assert await persona.render_message('dm_welcome', name='Rohan') == \
        'LEGACY DM WORKING'


async def test_unlimited_emojis_and_media_toggles(db):
    persona = PersonaStore(db)
    await persona.save_behaviour({'max_emojis': 1, 'unlimited_emojis': True})
    out = await persona.apply_quality('Hi 😀😀😀🔥🔥 there')
    assert out == 'Hi 😀😀😀🔥🔥 there'
    prompt = await persona.prompt_block()
    assert 'no emoji cap' in prompt
    assert 'Keep emojis to at most' not in prompt
    await persona.save_behaviour({
        'media': {'auto_send_assets': False,
                  'attach_reference_image': False}})
    prompt = await persona.prompt_block()
    assert 'send the matching saved file/photo' not in prompt
    assert 'matches a saved reference image' not in prompt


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
    # Built-in moderation lists ship as the defaults (prefilled/editable).
    assert 'chutiya' in defaults['abuse_words']
    assert 'scam' in defaults['fraud_phrases']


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


async def test_global_defaults_inherit_to_existing_groups(db):
    '''Unpinned keys follow global defaults; pinned keys stay group-specific.'''
    groups = GroupStore(db)
    await groups.ensure_group(-100, 'Demo')
    assert (await groups.effective_settings(-100))['link_removal'] is True
    await groups.save_global_settings(
        {'link_removal': False, 'welcome_message': 'Global welcome'})
    effective = await groups.effective_settings(-100)
    assert effective['link_removal'] is False
    assert effective['welcome_message'] == 'Global welcome'
    # pin one key for this group only
    await groups.update_settings(-100, {'welcome_message': 'Own welcome'})
    record = await groups.get_group(-100)
    assert record['settings'] == {'welcome_message': 'Own welcome'}
    await groups.save_global_settings(
        {'welcome_message': 'Global v2', 'link_removal': True})
    effective = await groups.effective_settings(-100)
    assert effective['welcome_message'] == 'Own welcome'
    assert effective['link_removal'] is True


async def test_global_defaults_save_all_fields_and_reload(db):
    '''Every field shown in the Group defaults drawer saves and reloads
    exactly (notes, toggles, flood numbers, blocked keywords).'''
    groups = GroupStore(db)
    payload = {
        'group_mode': 'mentions', 'name': 'Acme',
        'join_link': 'https://t.me/x', 'welcome_message': 'Welcome {name}',
        'goodbye_message': 'Bye', 'notes': 'AI notes here',
        'bot_muted': False, 'links_allowed': True, 'link_removal': True,
        'abuse_removal': True, 'fraud_removal': True, 'bot_removal': True,
        'flood_enabled': True, 'flood_limit': 8, 'flood_window_seconds': 10,
        'blocked_keywords': ['spamword', 'crypto scam'],
        'abuse_words': ['nalayak'], 'fraud_phrases': ['instant paisa scheme'],
        'blocked_links': ['spam.example'], 'allowed_links': ['btcindia.online'],
    }
    saved = await groups.save_global_settings(payload)
    for key, value in payload.items():
        assert saved[key] == value, key
    loaded = await groups.global_settings()
    for key, value in payload.items():
        assert loaded[key] == value, key
    await groups.ensure_group(-200, 'Fresh')
    effective = await groups.effective_settings(-200)
    assert effective['notes'] == 'AI notes here'
    assert effective['flood_enabled'] is True
    assert effective['blocked_keywords'] == ['spamword', 'crypto scam']
    assert effective['abuse_words'] == ['nalayak']
    assert effective['fraud_phrases'] == ['instant paisa scheme']
    assert effective['blocked_links'] == ['spam.example']
    assert effective['allowed_links'] == ['btcindia.online']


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
    # media with no text at all: bot removal still applies, others pass
    assert GroupStore.moderate('', settings, sender_is_bot=True) == [
        {'action': 'delete', 'reason': 'bot message'}]
    assert GroupStore.moderate('', settings) == []
    # a media caption is moderated exactly like message text
    caption = GroupStore.moderate('you are a chutiya', settings)
    assert any(a['reason'] == 'abuse' for a in caption)
    # Blocked-list matching is scheme-insensitive: a bare t.me link matches
    # a blocked https:// entry even when links are generally allowed.
    allowed_settings = dict(DEFAULT_GROUP_SETTINGS, links_allowed=True)
    bare = GroupStore.moderate('join t.me/Rohsir now', allowed_settings,
                                blocked_links=['https://t.me/Rohsir'])
    assert any(a['reason'] == 'disallowed link' for a in bare)
    # Shortener links are detected (bit.ly has an unlisted TLD + path).
    short = GroupStore.moderate('free paisa https://bit.ly/abc123', settings)
    assert any(a['reason'] == 'disallowed link' for a in short)
    # Standalone scam/fraud words count as fraud claims.
    assert any(a['reason'] == 'fraud claim'
               for a in GroupStore.moderate('yeh scam hai', settings))
    assert any(a['reason'] == 'fraud claim'
               for a in GroupStore.moderate('yeh fraud hai bhai', settings))
    # Common Hinglish abuse variants are caught too.
    assert any(a['reason'] == 'abuse'
               for a in GroupStore.moderate('bhenchod tu', settings))
    # Custom value lists from group settings (editable in Group defaults):
    # abuse words, fraud phrases, blocked/allowed links.
    custom = dict(DEFAULT_GROUP_SETTINGS,
                  abuse_words=['nalayak'],
                  fraud_phrases=['instant paisa scheme'],
                  blocked_links=['spam.example'],
                  allowed_links=['btcindia.online'])
    assert any(a['reason'] == 'abuse'
               for a in GroupStore.moderate('tu nalayak hai', custom))
    assert any(a['reason'] == 'fraud claim'
               for a in GroupStore.moderate(
                   'join my instant paisa scheme today', custom))
    assert any(a['reason'] == 'disallowed link'
               for a in GroupStore.moderate(
                   'visit spam.example/page now', custom))
    # Allowed-links entry protects the link even with links off.
    strict = dict(custom, links_allowed=False)
    assert GroupStore.moderate('visit btcindia.online/join now', strict) == []
    # Removing a built-in word from the editable list really removes it:
    # the saved list is the source of truth, there is no hidden regex.
    trimmed = dict(DEFAULT_GROUP_SETTINGS, abuse_words=['nalayak'])
    assert GroupStore.moderate('you are a chutiya', trimmed) == []
    assert any(a['reason'] == 'abuse'
               for a in GroupStore.moderate('tu nalayak hai', trimmed))


def _moderation_bot(deleted):
    from types import SimpleNamespace

    class Bot:
        username = 'testbot'
        id = 777

        async def delete_message(self, chat_id, message_id):
            deleted.append((chat_id, message_id))

        async def get_chat_member(self, chat_id, user_id):
            return SimpleNamespace(status='member')

    return Bot()


async def test_edited_group_message_is_moderated(db):
    '''Editing a clean group message into a scam/abuse message must not
    bypass moderation (edited updates never reach reply handlers).'''
    from sirchatalot.tg import handlers

    center, persona, groups, cfg = make_center(db)
    await groups.ensure_group(-1001, 'Test Group')
    await groups.update_settings(-1001, {
        'links_allowed': False, 'link_removal': True,
        'abuse_removal': True, 'fraud_removal': True})
    services = Services(cfg=cfg, db=db, registry=None, chat=None,
                        persona=persona, groups=groups, commands=center)
    deleted = []
    from types import SimpleNamespace
    ctx = SimpleNamespace(
        bot=_moderation_bot(deleted),
        application=type('A', (), {'bot_data': {'services': services}})())
    update = FakeUpdate('guaranteed returns, double your money', 42,
                        chat_id=-1001, chat_type='supergroup')
    update.message = None  # edited_message update shape
    update.effective_chat.title = 'Test Group'
    await handlers.moderate_edited_message(update, ctx)
    assert deleted == [(-1001, 1)]


async def test_denied_user_group_message_still_moderated(db):
    '''Users without bot access never reach the handler body (auth
    decorator returns first) — their abusive group messages must still
    be deleted by the pre-moderation hook.'''
    from types import SimpleNamespace

    from sirchatalot.tg import handlers

    center, persona, groups, cfg = make_center(db)
    cfg.telegram.access_codes = ('secretcode',)
    await groups.ensure_group(-1001, 'Test Group')
    services = Services(cfg=cfg, db=db, registry=None, chat=None,
                        persona=persona, groups=groups, commands=center)
    center.services = services
    deleted = []
    ctx = SimpleNamespace(
        bot=_moderation_bot(deleted),
        application=type('A', (), {'bot_data': {'services': services}})())
    update = FakeUpdate('you are a chutiya', 42, chat_id=-1001,
                        chat_type='supergroup')
    update.effective_chat.title = 'Test Group'
    await handlers.answer(update, ctx)
    assert deleted == [(-1001, 1)]


async def test_anonymous_admin_message_is_never_moderated(db):
    '''Admins posting anonymously (no from_user, sender_chat = the group)
    must be treated as admins: their messages are never deleted, while a
    message from any other chat-as-sender still is.'''
    from types import SimpleNamespace

    from sirchatalot.tg import handlers

    center, persona, groups, cfg = make_center(db)
    await groups.ensure_group(-1001, 'Test Group')
    await groups.update_settings(-1001, {
        'links_allowed': False, 'link_removal': True,
        'abuse_removal': True, 'fraud_removal': True})
    services = Services(cfg=cfg, db=db, registry=None, chat=None,
                        persona=persona, groups=groups, commands=center)
    deleted = []
    ctx = SimpleNamespace(
        bot=_moderation_bot(deleted),
        application=type('A', (), {'bot_data': {'services': services}})())

    anon = FakeUpdate('you are a chutiya https://spam.example', 42,
                      chat_id=-1001, chat_type='supergroup')
    anon.effective_chat.title = 'Test Group'
    anon.effective_user = None  # anonymous admin: no from_user
    anon.message.sender_chat = SimpleNamespace(id=-1001)
    assert await handlers._is_group_admin(anon, ctx) is True
    await handlers._group_message_allowed(anon, ctx, services)
    assert deleted == []

    # Sender is a *different* chat (e.g. a linked channel post): not an
    # anonymous admin, so moderation still deletes the abusive message.
    other = FakeUpdate('you are a chutiya', 42, chat_id=-1001,
                       chat_type='supergroup')
    other.effective_chat.title = 'Test Group'
    other.effective_user = None
    other.message.sender_chat = SimpleNamespace(id=-9999)
    assert await handlers._is_group_admin(other, ctx) is False
    await handlers._group_message_allowed(other, ctx, services)
    assert deleted == [(-1001, 1)]


async def test_learning_asset_delivered_on_tag_request(db):
    '''When a user asks for a tagged company file in chat, the bot sends
    the actual stored file; unrelated chat text does not trigger it.'''
    from types import SimpleNamespace

    from sirchatalot.tg import handlers

    center, persona, groups, cfg = make_center(db)
    await db.put_document('common', 'btc-guide.pdf', b'%PDF-btc-guide',
                          source='learning', replace=True)
    await db.collection('learning_assets').insert_one({
        '_id': 'asset_1', 'id': 'asset_1', 'filename': 'btc-guide.pdf',
        'kind': 'pdf', 'tag': 'BTC platform', 'status': 'stored'})
    services = Services(cfg=cfg, db=db, registry=None, chat=None,
                        persona=persona, groups=groups, commands=center)
    sent = []

    class Bot:
        username = 'testbot'
        id = 777

        async def send_document(self, chat_id, document, filename=None,
                                caption=None, **kwargs):
            sent.append((chat_id, filename))

    fake_ctx = SimpleNamespace(
        bot=Bot(),
        application=type('A', (), {'bot_data': {'services': services}})())

    miss = FakeUpdate('hello, kaisi ho?', 42)
    assert await handlers._maybe_deliver_learning_asset(
        miss, fake_ctx, services, miss.message.text) is False
    assert sent == []

    hit = FakeUpdate('BTC platform ki file bhej do', 42)
    assert await handlers._maybe_deliver_learning_asset(
        hit, fake_ctx, services, hit.message.text) is True
    assert sent == [(-5, 'btc-guide.pdf')]

    # /pdf <tag> command path resolves the same asset.
    cmd_ctx = ctx(42, chat_id=-5, args=['BTC'])
    cmd_ctx.bot = Bot()
    result = await center._send_configured_document(cmd_ctx)
    assert result.ok is True
    assert result.data['filename'] == 'btc-guide.pdf'
    assert sent[-1] == (-5, 'btc-guide.pdf')


async def test_learning_asset_natural_ask_delivery(db):
    '''Plain-chat asks deliver the matching saved file, no command
    needed: "company pdf" sends the PDF, "apk do" sends the APK, and
    mere discussion of a photo sends nothing.'''
    from types import SimpleNamespace

    from sirchatalot.tg import handlers

    center, persona, groups, cfg = make_center(db)
    files = {
        'company.pdf': ('Company profile', b'%PDF-company'),
        'app.apk': ('Android app', b'PK-apk-bytes'),
        'beach.jpg': ('beach photo', b'jpeg-beach'),
        'refund.pdf': ('Refund policy', b'%PDF-refund'),
    }
    for i, (filename, (tag, payload)) in enumerate(files.items()):
        await db.put_document('common', filename, payload,
                              source='learning', replace=True)
        await db.collection('learning_assets').insert_one({
            '_id': f'asset_nat_{i}', 'id': f'asset_nat_{i}',
            'filename': filename, 'kind': 'file', 'tag': tag,
            'status': 'stored'})
    services = Services(cfg=cfg, db=db, registry=None, chat=None,
                        persona=persona, groups=groups, commands=center)
    sent = []

    class Bot:
        username = 'testbot'
        id = 777

        async def send_document(self, chat_id, document, filename=None,
                                caption=None, **kwargs):
            sent.append(filename)

    fake_ctx = SimpleNamespace(
        bot=Bot(),
        application=type('A', (), {'bot_data': {'services': services}})())

    async def ask(text):
        upd = FakeUpdate(text, 42)
        return await handlers._maybe_deliver_learning_asset(
            upd, fake_ctx, services, text)

    assert await ask('company pdf') is True
    assert sent == ['company.pdf']
    sent.clear()
    assert await ask('apk do') is True
    assert sent == ['app.apk']
    sent.clear()
    assert await ask('refund policy pdf bhej do') is True
    assert sent == ['refund.pdf']
    sent.clear()
    assert await ask('yeh photo bahut achhi hai') is False
    assert sent == []
    assert await ask('hello kaisi ho') is False
    assert sent == []


async def test_learning_asset_image_delivery_sends_photo_and_text(db):
    '''Image asks deliver the saved image as a photo with ONE short
    caption (control: admin caption > RAG first line > tag) and no OCR
    dump or follow-up text — the long excerpt stays in the knowledge base.'''
    from types import SimpleNamespace

    from sirchatalot.tg import handlers

    center, persona, groups, cfg = make_center(db)
    await db.put_document('common', 'shop.jpg', b'jpeg-shop', source='learning',
                          replace=True)
    await db.collection('learning_assets').insert_one({
        '_id': 'asset_img_1', 'id': 'asset_img_1', 'filename': 'shop.jpg',
        'kind': 'image', 'tag': 'Shop photo',
        'excerpt': 'TEXT: SAN ANTONIO SPURS 2026-2027 LIVE BROADCAST '
                   'DESCRIPTION: ' + ('x' * 1100),
        'status': 'indexed'})
    services = Services(cfg=cfg, db=db, registry=None, chat=None,
                        persona=persona, groups=groups, commands=center)
    photos, texts, docs = [], [], []

    class Bot:
        username = 'testbot'
        id = 777

        async def send_photo(self, chat_id, photo, caption=None, **kwargs):
            photos.append((chat_id, caption))

        async def send_document(self, chat_id, document, filename=None,
                                caption=None, **kwargs):
            docs.append((filename, caption))

        async def send_message(self, chat_id, text, **kwargs):
            texts.append(text)

    fake_ctx = SimpleNamespace(
        bot=Bot(),
        application=type('A', (), {'bot_data': {'services': services}})())

    upd = FakeUpdate('shop photo bhej do', 42)
    assert await handlers._maybe_deliver_learning_asset(
        upd, fake_ctx, services, upd.message.text) is True
    assert len(photos) == 1 and docs == []
    caption = photos[0][1]
    assert caption == 'SAN ANTONIO SPURS 2026-2027 LIVE BROADCAST'
    assert 'TEXT:' not in caption and 'DESCRIPTION' not in caption
    assert len(caption) <= 160
    assert texts == []

    # Admin caption (control) wins over RAG and tag.
    await db.collection('learning_assets').update_one(
        {'_id': 'asset_img_1'},
        {'$set': {'caption': 'Hamari dukaan — subah 9 se raat 9'}})
    upd = FakeUpdate('shop photo bhej do', 42)
    assert await handlers._maybe_deliver_learning_asset(
        upd, fake_ctx, services, upd.message.text) is True
    assert photos[-1][1] == 'Hamari dukaan — subah 9 se raat 9'
    assert texts == []

    # No admin caption and no RAG text: tag is the caption; long admin
    # captions are cut to one short line at a word boundary.
    assert handlers._asset_caption(
        {'tag': 'Company profile', 'excerpt': ''}, 'x.pdf') \
        == 'Company profile'
    assert handlers._asset_caption(
        {'tag': 'Company profile', 'excerpt': 'TEXT: dump'}, 'x.pdf') \
        == 'dump'
    long_caption = handlers._asset_caption(
        {'caption': 'word ' * 80}, 'x.pdf')
    assert len(long_caption) <= 200 and long_caption.endswith('word')


async def test_question_attaches_reference_image_with_behaviour_caption(db):
    '''Screenshot style: "profit kya hai?" jaise sawal par topic-match
    reference image AI jawab ke saath caption attach karke jati hai.
    Caption behaviour se short rehta hai (emoji cap + char cap), lamba
    jawab ka bacha hissa follow-up text me jata hai. Be-topic sawal par
    kuch attach nahi hota.'''
    from types import SimpleNamespace

    from sirchatalot.tg import handlers

    center, persona, groups, cfg = make_center(db)
    await db.put_document('common', 'spurs.png', b'png-spurs',
                          source='learning', replace=True)
    await db.collection('learning_assets').insert_one({
        '_id': 'asset_ref_1', 'id': 'asset_ref_1', 'filename': 'spurs.png',
        'kind': 'image', 'tag': 'Spurs Live daily profit',
        'excerpt': 'DAILY 2% TO 5% PROFIT promotion poster',
        'status': 'indexed'})
    services = Services(cfg=cfg, db=db, registry=None, chat=None,
                        persona=persona, groups=groups, commands=center)
    photos, texts = [], []

    class Bot:
        username = 'testbot'
        id = 777

        async def send_photo(self, chat_id, photo, caption=None, **kwargs):
            photos.append((chat_id, caption))

        async def send_document(self, chat_id, document, filename=None,
                                caption=None, **kwargs):
            photos.append((chat_id, caption))

        async def send_message(self, chat_id, text, **kwargs):
            texts.append(text)

    fake_ctx = SimpleNamespace(
        bot=Bot(),
        application=type('A', (), {'bot_data': {'services': services}})())

    # "profit kya hai?" -> image + answer caption. Default behaviour
    # emoji cap is 1, so only the first emoji survives in the caption.
    upd = FakeUpdate('profit kya hai?', 42)
    assert await handlers._maybe_attach_reference_image(
        upd, fake_ctx, services, 'profit kya hai?',
        '🏀 Daily 2% to 5% profit milta hai.\n\n🚀 Join karo') is True
    assert len(photos) == 1
    caption = photos[0][1]
    assert caption.startswith('🏀 Daily 2% to 5% profit')
    assert '🚀' not in caption
    assert texts == []

    # Bohot lamba jawab: caption short (<=700) + bacha text follow-up me.
    photos.clear()
    long_answer = 'Profit daily 2% se 5% tak hota hai. ' * 40
    upd = FakeUpdate('profit kya hai?', 42)
    assert await handlers._maybe_attach_reference_image(
        upd, fake_ctx, services, 'profit kya hai?', long_answer) is True
    assert len(photos) == 1
    assert 0 < len(photos[0][1]) <= 700
    assert texts and 'Profit daily' in texts[0]

    # Be-topic sawal: koi image attach nahi.
    photos.clear()
    texts.clear()
    upd = FakeUpdate('hello kaisi ho?', 42)
    assert await handlers._maybe_attach_reference_image(
        upd, fake_ctx, services, 'hello kaisi ho?',
        'Mai theek hoon, tum batao') is False
    assert photos == [] and texts == []


def test_reference_image_ignores_company_brand_tokens():
    '''Generic company-name questions must not attach a random poster;
    specific topic words still match the right image.'''
    from sirchatalot.tg import handlers

    assets = [
        {'filename': 'loss.png', 'kind': 'image',
         'tag': 'Spurs Live Loss Protection', 'excerpt': ''},
        {'filename': 'income.png', 'kind': 'image',
         'tag': 'Spurs Live Income Plan', 'excerpt': ''},
    ]
    brand = {'spurs', 'live'}
    assert handlers._reference_image_doc(
        assets, 'Spurs Live ke baare me batao', brand) is None
    match = handlers._reference_image_doc(
        assets, 'income plan ke baare me batao', brand)
    assert match is assets[1]
    assert handlers._reference_image_doc(
        assets, 'income plan ke baare me batao', set()) is not None


async def test_rag_knowledge_files_are_never_delivered(db):
    '''Knowledge-base (RAG) files are never sent, listed or offered by the
    document commands or natural chat asks; only tagged company files are.'''
    from types import SimpleNamespace

    from sirchatalot.tg import handlers

    center, persona, groups, cfg = make_center(db)
    await db.upsert_file('999', 'internal-notes.pdf', 'secret rag text', True)
    await db.put_document('999', 'internal-notes.pdf', b'%PDF-secret',
                          'application/pdf')
    await db.upsert_file('common', 'shared-rag.pdf', 'shared rag text', True)
    await db.put_document('common', 'shared-rag.pdf', b'%PDF-shared-rag',
                          'application/pdf')
    services = Services(cfg=cfg, db=db, registry=None, chat=None,
                        persona=persona, groups=groups, commands=center)
    sent = []

    class Bot:
        username = 'testbot'
        id = 777

        async def send_document(self, chat_id, document, filename=None,
                                caption=None, **kwargs):
            sent.append(filename)

        async def send_message(self, chat_id, text, **kwargs):
            pass

    fake_ctx = SimpleNamespace(
        bot=Bot(),
        application=type('A', (), {'bot_data': {'services': services}})())

    for text in ('internal notes pdf bhej do', 'shared rag pdf',
                 'internal-notes.pdf', '/pdf internal-notes'):
        upd = FakeUpdate(text, 999)
        assert await handlers._maybe_deliver_learning_asset(
            upd, fake_ctx, services, text) is False
    assert sent == []

    cmd_ctx = ctx(999, role=ROLE_MASTER, chat_id=-5, args=[])
    cmd_ctx.bot = Bot()
    pdf = await center._send_configured_document(cmd_ctx)
    assert pdf.ok is False
    details = await center._cmd_details(ctx(999, role=ROLE_MASTER, chat_id=-5),
                                        {})
    assert 'internal-notes.pdf' not in details.text
    assert 'shared-rag.pdf' not in details.text
    assert sent == []

    # A tagged company file is still delivered (and only it).
    await db.put_document('common', 'company-profile.pdf',
                          b'%PDF-company', 'application/pdf',
                          source='learning', replace=True)
    await db.collection('learning_assets').insert_one({
        '_id': 'asset_company', 'id': 'asset_company',
        'filename': 'company-profile.pdf', 'kind': 'pdf',
        'tag': 'Company profile', 'status': 'indexed'})
    upd = FakeUpdate('company profile pdf bhej do', 999)
    assert await handlers._maybe_deliver_learning_asset(
        upd, fake_ctx, services, upd.message.text) is True
    assert sent == ['company-profile.pdf']
    details = await center._cmd_details(ctx(999, role=ROLE_MASTER, chat_id=-5),
                                        {})
    assert 'company-profile.pdf' in details.text
    assert 'internal-notes.pdf' not in details.text
    assert 'shared-rag.pdf' not in details.text


async def test_masked_text_link_entity_is_moderated(db):
    '''A masked link (visible text differs from the target URL) must be
    moderated by its hidden entity URL, not just its visible text.'''
    from types import SimpleNamespace

    from sirchatalot.tg import handlers

    center, persona, groups, cfg = make_center(db)
    await groups.ensure_group(-1001, 'Test Group')
    await groups.update_settings(-1001, {
        'links_allowed': False, 'link_removal': True,
        'abuse_removal': True, 'fraud_removal': True})
    services = Services(cfg=cfg, db=db, registry=None, chat=None,
                        persona=persona, groups=groups, commands=center)
    deleted = []
    ctx = SimpleNamespace(
        bot=_moderation_bot(deleted),
        application=type('A', (), {'bot_data': {'services': services}})())
    update = FakeUpdate('click here', 42, chat_id=-1001,
                        chat_type='supergroup')
    update.effective_chat.title = 'Test Group'
    update.message.entities = [
        SimpleNamespace(url='https://t.me/Rohsir', type='text_link')]
    await handlers._group_message_allowed(update, ctx, services)
    assert deleted == [(-1001, 1)]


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
    # Other bots: replied to by default, ignored only when the toggle is on
    assert not GroupStore.should_reply('hello', every, mentioned=True,
                                       is_bot=True, behaviour=behaviour)
    assert GroupStore.should_reply('hello', every, mentioned=True,
                                   is_bot=True, behaviour={})
    assert GroupStore.should_reply('hello', every, mentioned=True, is_bot=True,
                                   behaviour={'ignore_bots': False})


async def test_ignore_bots_prompt_rule_only_when_enabled(db):
    '''Ignore-bots rule is silent (never leaked) and off by default.'''
    store = PersonaStore(db)
    prompt = await store.prompt_block()
    assert 'messages from other bots' not in prompt  # default: reply to bots
    await store.save_behaviour({'ignore_bots': True})
    prompt = await store.prompt_block()
    assert 'Silently ignore messages from other bots' in prompt
    assert 'Do not respond to messages from bots.' not in prompt


async def test_group_welcome_rendering(db):
    groups = GroupStore(db)
    await groups.ensure_group(-1, 'Team')
    await groups.set_setting(-1, 'welcome_message', 'Hi {name}, welcome to {group}')
    text = await groups.render_welcome(-1, name='Asha')
    assert text == 'Hi Asha, welcome to Team'
    # Link form: with user_id the name becomes a clickable mention and
    # the rest of the template is HTML-escaped.
    linked = await groups.render_welcome(-1, name='Asha', user_id=4242)
    assert linked == 'Hi <a href="tg://user?id=4242">Asha</a>, welcome to Team'
    await groups.set_setting(-1, 'goodbye_message', 'Goodbye {name} & <bye>!')
    bye = await groups.render_welcome(
        -1, name='Asha <B>', goodbye=True, user_id=4242)
    assert bye == ('Goodbye <a href="tg://user?id=4242">Asha &lt;B&gt;</a>'
                   ' &amp; &lt;bye&gt;!')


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
    # Regular users are sent no command list at all (admins only)
    assert user_help.text == ''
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

            async def set_my_commands(self, commands, scope=None, **kwargs):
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
        http.fake_bot = application.bot
        http.moderation_calls = application.bot.moderation_calls
        yield http


async def test_chat_upload_accepts_photo_over_1mb(api):
    '''Real photos (> aiohttp's default 1 MB body limit) attach successfully.'''
    import base64
    import io
    import os

    from PIL import Image

    raw = Image.frombytes('RGB', (1400, 1400), os.urandom(1400 * 1400 * 3))
    buf = io.BytesIO()
    raw.save(buf, format='JPEG', quality=95)
    jpeg = buf.getvalue()
    assert len(jpeg) > 1024 * 1024
    response = await api.post('/api/chat/upload', json={
        'filename': 'photo.jpg', 'content_type': 'image/jpeg',
        'data': 'data:image/jpeg;base64,' + base64.b64encode(jpeg).decode()})
    assert response.status == 200
    data = await response.json()
    assert data['ok'] is True and data['kind'] == 'image' and data['attached'] is True
    # The stored photo is exposed to the chat UI as a renderable image
    history = await (await api.get('/api/chat')).json()
    image_msgs = [m for m in history['messages'] if m.get('images')]
    assert image_msgs, 'uploaded image missing from chat history payload'
    assert image_msgs[-1]['images'][0].startswith('data:image/jpeg;base64,')


def test_message_images_only_data_urls():
    '''Only inline data:image URLs are passed to the dashboard chat UI.'''
    from sirchatalot.dashboard import _message_images
    msg = {'content': [
        {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,AAA'}},
        {'type': 'image_url', 'image_url': {'url': 'https://evil.example/x.png'}},
        {'type': 'text', 'text': 'hi'}]}
    assert _message_images({'content': [
        {'type': 'image_url', 'image_url': {'url': 's3://bkt/chat/1.jpg'}}]}) == [
        '/api/storage/object?bucket=bkt&key=chat/1.jpg']
    assert _message_images(msg) == ['data:image/jpeg;base64,AAA']
    assert _message_images({'content': 'plain text'}) == []
    assert _message_images({}) == []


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


def test_dedicated_telegram_and_behaviour_pages():
    '''Legacy Telegram/Behaviour pages redirect into unified dashboard sections.'''
    with open('web/telegram.html', 'r', encoding='utf-8') as f:
        telegram = f.read()
    for marker in ('/dashboard.html#studio', 'location.replace',
                   'Legacy Telegram Control Center'):
        assert marker in telegram, marker
    with open('web/behaviour.html', 'r', encoding='utf-8') as f:
        behaviour = f.read()
    for marker in ('/dashboard.html#behaviour', 'location.replace'):
        assert marker in behaviour, marker
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
        dashboard = f.read()
    # One page now carries the old Telegram and Behaviour controls.
    for marker in ('data-nav="studio"', 'data-nav="audience"',
                   'data-nav="behaviour"', 'id="instructionBox"',
                   'data-act="prompt-example"', 'id="bcPicks"',
                   'data-act="group-member"',
                   'data-act="group-message"', '/api/telegram/ai-plan',
                   '/api/telegram/ai-apply', '/api/broadcasts/upload'):
        assert marker in dashboard, marker
    # the redundant first-DM control is gone from every surface
    assert 'id="pcWelcome"' not in behaviour
    assert 'id="pcWelcome"' not in dashboard
    # Sarvam-style single prompt box: old multi-box prompt UI is gone
    for gone in ('id="promptConfigInput"', 'id="promptConfigPreview"',
                 'id="bMaster"', 'id="bPrivatePrompt"', 'id="bGroupPrompt"',
                 'id="ip_greeting"', 'id="ip_guardrails"',
                 'data-act="save-instruction-page"'):
        assert gone not in dashboard, gone


def test_knowledge_base_ui_in_unified_dashboard():
    '''RAG/knowledge management is present in the unified dashboard.'''
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    for marker in ('data-nav="knowledge"', "rag:'knowledge'",
                   'id="ragFile"', 'id="ragText"', 'id="ragTextName"',
                   'id="ragQuery"', 'id="ragDocs"', 'id="ragFilter"',
                   'id="ragHits"', 'id="ragChunk"', 'id="ragTopK"',
                   'data-act="rag-save-text"', 'data-act="rag-example"',
                   'data-act="rag-search"', 'data-act="rag-reindex"',
                   'data-act="rag-del"', 'data-act="rag-edit"',
                   'data-act="rag-config"', '/api/rag/upload',
                   '/api/rag/search', '/api/rag/reindex', '/api/rag/config'):
        assert marker in html, marker
    # dashboard knowledge is indexed for everyone, not just the admin chat
    assert "owner:'common'" in html
    assert 'Shared with all users' in html
    assert 'RAG_TEXT_EXAMPLE' in html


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


async def test_broadcast_upload_stages_media_for_send(api, db):
    '''Local media is staged by token and consumed by the next broadcast.'''
    import base64
    png = base64.b64encode(b'\x89PNG\r\n\x1a\n' + b'0' * 48).decode()
    up = await (await api.post('/api/broadcasts/upload', json={
        'filename': 'promo.png', 'content_type': 'image/png',
        'data': 'data:image/png;base64,' + png})).json()
    assert up['ok'] is True and up['kind'] == 'photo'
    assert up['size'] == 56 and up['media_token']
    # bad base64 is rejected before anything is staged
    bad = await api.post('/api/broadcasts/upload', json={
        'filename': 'x.png', 'data': 'not base64 !!'})
    assert bad.status == 400

    await api.post('/api/groups', json={'chat_id': '-700', 'title': 'Media'})
    sent = await (await api.post('/api/broadcasts', json={
        'actor_id': 999, 'kind': 'photo', 'text': 'Promo',
        'media_token': up['media_token'], 'group_ids': ['-700']})).json()
    assert sent['ok'] is True and sent['sent'] == 1


async def test_broadcast_multiple_photos_album_and_overlay_2x(api, db):
    '''Composer multi-select: several staged photos send as one album
    (media_tokens), tokens are consumed on success, and a non-photo in
    the batch is rejected. Overlay limits/render size are 2x.'''
    import base64

    png = 'data:image/png;base64,' + base64.b64encode(
        b'\x89PNG\r\n\x1a\n' + b'0' * 48).decode()

    async def upload(name, ctype, data):
        return await (await api.post('/api/broadcasts/upload', json={
            'filename': name, 'content_type': ctype, 'data': data})).json()

    up1 = await upload('a.png', 'image/png', png)
    up2 = await upload('b.png', 'image/png', png)
    assert up1['kind'] == 'photo' and up2['kind'] == 'photo'
    await api.post('/api/groups', json={'chat_id': '-701', 'title': 'Album'})
    sent = await (await api.post('/api/broadcasts', json={
        'actor_id': 999, 'kind': 'photo', 'text': 'Album promo',
        'media_token': up1['media_token'],
        'media_tokens': [up1['media_token'], up2['media_token']],
        'group_ids': ['-701']})).json()
    assert sent['ok'] is True and sent['sent'] == 1 and sent['failed'] == 0
    # All album tokens consumed on success: retry fails loudly.
    again = await api.post('/api/broadcasts', json={
        'actor_id': 999, 'kind': 'photo', 'text': 'Album promo',
        'media_token': up1['media_token'],
        'media_tokens': [up1['media_token'], up2['media_token']],
        'group_ids': ['-701']})
    assert again.status == 400

    # A document mixed into a multi-file batch is rejected.
    doc = await upload('doc.pdf', 'application/pdf',
                       'data:application/pdf;base64,' + base64.b64encode(
                           b'%PDF-1.4 fake').decode())
    up3 = await upload('c.png', 'image/png', png)
    mixed = await api.post('/api/broadcasts', json={
        'actor_id': 999, 'kind': 'photo', 'text': 'Mixed',
        'media_token': up3['media_token'],
        'media_tokens': [up3['media_token'], doc['media_token']],
        'group_ids': ['-701']})
    assert mixed.status == 400
    assert 'photos only' in (await mixed.json())['error']

    # Frontend: file input allows multiple selection and sends tokens.
    with open('web/dashboard.html', encoding='utf-8') as f:
        html = f.read()
    assert 'id="bcFile" multiple' in html
    assert 'handleBcFiles' in html
    assert 'payload.media_tokens' in html

    # Overlay: ONLY the stamp is 2x (screen-relative); the upload limit
    # stays 2 MB and receipt capture sizes are unchanged per device.
    from sirchatalot.payment_screenshot import (
        MAX_OVERLAY_BYTES, MOBILE_PLAYWRIGHT_DEVICES, MOBILE_VIEWPORTS,
        decode_overlay_upload, stamp_size_for_viewport)
    assert MAX_OVERLAY_BYTES == 2 * 1024 * 1024
    try:
        decode_overlay_upload(
            'data:image/png;base64,' + base64.b64encode(
                b'\x89PNG\r\n\x1a\n' + b'\x00' * (3 * 1024 * 1024)).decode(),
            'big.png')
        raise AssertionError('3 MB overlay should exceed the 2 MB limit')
    except ValueError as exc:
        assert 'too large' in str(exc)
    # Stamp scales with screen width at 2x the original proportion:
    # ~165-200px on a 412px screen, smaller on 360px, bigger on 430px.
    for _ in range(50):
        assert 160 <= stamp_size_for_viewport(412) <= 205
    small = [stamp_size_for_viewport(360) for _ in range(50)]
    large = [stamp_size_for_viewport(430) for _ in range(50)]
    assert max(small) < min(large) + 40
    assert sum(small) / len(small) < sum(large) / len(large)
    # Multi phone screen sizes for realism.
    assert len(MOBILE_VIEWPORTS) >= 10
    assert len({v['width'] for v in MOBILE_VIEWPORTS}) >= 6
    assert len(MOBILE_PLAYWRIGHT_DEVICES) >= 12
    with open('sirchatalot/payment_screenshot.py', encoding='utf-8') as f:
        src = f.read()
    assert 'halfDiag' in src  # stamp clamped inside every screen


async def test_broadcast_all_users_union_and_audience(api, db):
    # Only bot-started users are broadcast targets: a private-seen
    # stamp or real bot replies (messages_sent > 0) counts; a lone
    # history doc / group-only trace does not (Telegram cannot deliver
    # a DM until the user opens one).
    await db.add_stats(777001, messages_sent=1)
    await db.save_history(777002, [{'role': 'user', 'content': 'hi there'}])
    await db.set_user_identity(777003, 'Third', 'third', private=True)
    sent = await (await api.post('/api/broadcasts', json={
        'actor_id': 999, 'kind': 'text', 'text': 'Hello everyone',
        'all_users': True, 'audience': 'users'})).json()
    assert sent['ok'] is True and sent['sent'] == 2 and sent['failed'] == 0
    # all_users resolves through _all_user_ids (already eligible-only),
    # so the history-only user is excluded before sending (skipped=0
    # because candidates never included them).
    assert sent['skipped'] == 0
    sent_chats = {kw['chat_id'] for kind, kw in api.moderation_calls
                  if kind == 'send_message'}
    assert sent_chats == {777001, 777003}
    # groups-only audience with no groups registered sends to nobody
    before = len(api.moderation_calls)
    denied = await api.post('/api/broadcasts', json={
        'actor_id': 999, 'kind': 'text', 'text': 'Groups only',
        'audience': 'groups'})
    assert denied.status == 400
    assert len(api.moderation_calls) == before


async def test_payment_screenshot_broadcast_and_schedules(api, db, monkeypatch):
    '''Payment receipts reuse BroadcastService and ScheduleService: fresh JPEG
    per send, captions editable or AI-written, album batch, and one-time
    schedule disabling.'''
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from sirchatalot.broadcasts import ScheduleService
    from sirchatalot.groups import GroupStore
    from sirchatalot.payment_screenshot import PaymentScreenshotService

    gen_calls = []

    async def fake_generate(self, template_id=None, config=None):
        gen_calls.append(template_id)
        return {
            'jpeg': b'\xff\xd8\xff\xd9',
            'image': 'data:image/jpeg;base64,/9j/2Q==',
            'caption': f'default caption {template_id}',
            'transaction': {'receiver_name': 'Test'},
            'template': {'id': template_id or 'random', 'label': 'Test'},
        }

    monkeypatch.setattr(PaymentScreenshotService, 'generate', fake_generate)
    photos = []

    async def fake_send_photo(self, **kwargs):
        photos.append(kwargs)
        return SimpleNamespace(message_id=5)

    monkeypatch.setattr(type(api.fake_bot), 'send_photo', fake_send_photo)

    await api.post('/api/groups', json={'chat_id': '-100', 'title': 'A'})

    sent = await (await api.post('/api/broadcasts', json={
        'actor_id': 999, 'kind': 'payment_screenshot',
        'payment_screenshot': True, 'payment_template': '',
        'text': 'Edited receipt caption', 'group_ids': ['-100'],
        'audience': 'groups'})).json()
    assert sent['ok'] is True and sent['sent'] == 1 and sent['failed'] == 0
    assert len(photos) == 1 and photos[0]['chat_id'] == -100
    assert photos[0]['caption'] == 'Edited receipt caption'
    assert gen_calls == [None]
    history = (await (await api.get('/api/broadcasts')).json())['history']
    assert any(h['kind'] == 'photo' and h['text'] == 'Edited receipt caption'
               for h in history)

    # Broadcast now also supports user multiselect (DMs) for Master.
    # (Recipients must be real started users now — never-started ids
    # are skipped up front instead of failing delivery.)
    await db.set_user_identity(777, 'DM User', 'dmuser', private=True)
    await db.set_user_identity(778, 'DM Two', 'dmtwo', private=True)
    dm = await (await api.post('/api/broadcasts', json={
        'actor_id': 999, 'payment_screenshot': True,
        'payment_template': '', 'text': 'DM receipt caption',
        'group_ids': [], 'user_ids': ['777'], 'all_users': False,
        'audience': 'users'})).json()
    assert dm['ok'] is True and dm['sent'] == 1 and dm['failed'] == 0
    assert len(photos) == 2 and photos[1]['chat_id'] == 777
    assert photos[1]['caption'] == 'DM receipt caption'

    # Payment broadcast user targeting is available to every actor, and
    # All users resolves reachable DM users.
    nonmaster = await (await api.post('/api/broadcasts', json={
        'actor_id': 555, 'payment_screenshot': True,
        'payment_template': '', 'text': 'Non-master DM',
        'group_ids': [], 'user_ids': ['778'], 'all_users': False,
        'audience': 'users'})).json()
    assert nonmaster['ok'] is True and nonmaster['sent'] == 1
    assert photos[2]['chat_id'] == 778
    await db.collection('users').insert_one(
        {'_id': 889, 'name': 'All DM', 'private_seen_at': 1})
    everyone = await (await api.post('/api/broadcasts', json={
        'actor_id': 555, 'payment_screenshot': True,
        'payment_template': '', 'text': 'All users DM',
        'group_ids': [], 'user_ids': [], 'all_users': True,
        'audience': 'users'})).json()
    assert everyone['ok'] is True and everyone['sent'] == 3
    assert {p['chat_id'] for p in photos[3:]} == {777, 778, 889}

    # Broadcast batch now sends every template in one run (albums, with an
    # individual-photo fallback); unknown templates still fail cleanly.
    before_batch = len(photos)
    batch_resp = await api.post('/api/broadcasts', json={
        'actor_id': 999, 'payment_screenshot': True,
        'payment_template': 'all', 'payment_batch': True,
        'text': 'Batch caption', 'group_ids': ['-100'], 'audience': 'groups'})
    assert batch_resp.status == 200
    batch = await batch_resp.json()
    assert batch['ok'] is True and batch['sent'] == 1 and batch['failed'] == 0
    assert len(photos) - before_batch >= 2
    assert all(p['caption'] == 'Batch caption'
               for p in photos[before_batch:])
    # Per-broadcast batch_limit override (Send-to control): exactly N
    # images go out this once, without a separate config save.
    before_limit = len(photos)
    limited_resp = await api.post('/api/broadcasts', json={
        'actor_id': 999, 'payment_screenshot': True,
        'payment_template': 'all', 'payment_batch': True,
        'batch_limit': 2,
        'text': 'Limited batch', 'group_ids': ['-100'], 'audience': 'groups'})
    assert limited_resp.status == 200
    limited = await limited_resp.json()
    assert limited['ok'] is True and limited['sent'] == 1
    assert len(photos) - before_limit == 2
    bad_limit = await api.post('/api/broadcasts', json={
        'actor_id': 999, 'payment_screenshot': True,
        'payment_template': 'all', 'payment_batch': True,
        'batch_limit': 101,
        'text': 'Too many', 'group_ids': ['-100'], 'audience': 'groups'})
    assert bad_limit.status == 400
    # Chosen template × N: batching one specific template generates
    # that many fresh receipts OF THAT template.
    state0 = await (await api.get('/api/payment-screenshot')).json()
    chosen_id = state0['templates'][0]['id']
    before_chosen = len(photos)
    gen_before = len(gen_calls)
    chosen_resp = await api.post('/api/broadcasts', json={
        'actor_id': 999, 'payment_screenshot': True,
        'payment_template': chosen_id, 'payment_batch': True,
        'batch_limit': 3,
        'text': 'Chosen template ×3', 'group_ids': ['-100'],
        'audience': 'groups'})
    assert chosen_resp.status == 200
    chosen = await chosen_resp.json()
    assert chosen['ok'] is True and chosen['sent'] == 1
    assert len(photos) - before_chosen == 3
    assert gen_calls[gen_before:] == [chosen_id] * 3
    unknown = await api.post('/api/broadcasts', json={
        'actor_id': 999, 'payment_screenshot': True,
        'payment_template': 'missing', 'group_ids': ['-100']})
    assert unknown.status == 404

    # Schedule validation and payment-state listing.
    bad = await api.post('/api/schedule', json={
        'hour': 9, 'minute': 30, 'kind': 'payment_screenshot',
        'payment_template': 'missing', 'group_ids': ['-100']})
    assert bad.status == 404
    saved = await (await api.post('/api/schedule', json={
        'hour': 9, 'minute': 30, 'date': '2026-11-26',
        'timezone': 'Asia/Kolkata', 'kind': 'payment_screenshot',
        'payment_screenshot': True, 'payment_template': '',
        'payment_batch': False, 'text': 'Schedule edited caption',
        'payment_ai_prompt': '', 'group_ids': ['-100'],
        'verified_only': False, 'notify_admin': True})).json()
    entry = saved['schedule']
    assert entry['kind'] == 'payment_screenshot'
    assert entry['payment_template_name'] == 'Random receipt'
    state = await (await api.get('/api/payment-screenshot')).json()
    assert any(s['id'] == entry['id'] for s in state['payment_schedules'])

    class Bot:
        def __init__(self):
            self.photos = []
            self.messages = []
            self.albums = []

        async def send_photo(self, **kwargs):
            self.photos.append(kwargs)
            return SimpleNamespace(message_id=5)

        async def send_message(self, **kwargs):
            self.messages.append(kwargs)
            return SimpleNamespace(message_id=6)

        async def send_media_group(self, chat_id, media, **kwargs):
            self.albums.append((chat_id, media))
            return [SimpleNamespace(message_id=i + 20)
                    for i in range(len(media))]

    bot = Bot()
    service = ScheduleService(db, GroupStore(db), bot, admin_id=999)
    await service.tick(datetime(2026, 11, 26, 4, 0, tzinfo=timezone.utc))
    assert len(bot.photos) == 1
    assert bot.photos[0]['chat_id'] == -100
    assert bot.photos[0]['caption'] == 'Schedule edited caption'
    assert any(m.get('chat_id') == 999 for m in bot.messages)
    remaining = await db.list_scheduled()
    assert next(s for s in remaining
                if s['id'] == entry['id'])['enabled'] is False

    # User-only payment schedule sends DMs, not groups.
    dm_saved = await (await api.post('/api/schedule', json={
        'hour': 9, 'minute': 30, 'date': '2026-11-26',
        'timezone': 'Asia/Kolkata', 'kind': 'payment_screenshot',
        'payment_template': '', 'text': 'Scheduled DM caption',
        'group_ids': [], 'user_ids': ['777'], 'all_users': False,
        'audience': 'users', 'verified_only': False})).json()
    assert dm_saved['schedule']['audience'] == 'users'
    assert dm_saved['schedule']['user_ids'] == ['777']
    await service.tick(datetime(2026, 11, 26, 4, 0, tzinfo=timezone.utc))
    assert len(bot.photos) == 2 and bot.photos[1]['chat_id'] == 777
    assert bot.photos[1]['caption'] == 'Scheduled DM caption'

    # Batch schedule sends every template as one album per group.
    album_saved = await (await api.post('/api/schedule', json={
        'hour': 9, 'minute': 30, 'date': '2026-11-27',
        'timezone': 'Asia/Kolkata', 'kind': 'payment_screenshot',
        'payment_template': 'all', 'payment_batch': True,
        'text': 'Album caption', 'group_ids': ['-100'],
        'verified_only': False})).json()
    assert album_saved['schedule']['payment_batch'] is True
    await service.tick(datetime(2026, 11, 27, 4, 0, tzinfo=timezone.utc))
    assert len(bot.albums) == 1
    album_chat, album_media = bot.albums[0]
    assert album_chat == -100 and len(album_media) >= 2
    assert album_media[0].caption == 'Album caption'

    # AI caption prompt is resolved at send time using the model engine.
    await (await api.post('/api/schedule', json={
        'hour': 9, 'minute': 30, 'date': '2026-11-28',
        'timezone': 'Asia/Kolkata', 'kind': 'payment_screenshot',
        'payment_template': '', 'text': 'fallback caption',
        'payment_ai_prompt': 'Payment received for order 42',
        'group_ids': ['-100'], 'verified_only': False})).json()
    engine = _FakeLearningEngine(['AI written receipt caption'])
    ai_service = ScheduleService(db, GroupStore(db), bot, admin_id=999,
                                 engine=engine)
    await ai_service.tick(datetime(2026, 11, 28, 4, 0, tzinfo=timezone.utc))
    assert bot.photos[-1]['caption'] == 'AI written receipt caption'

    # Interval auto-broadcast: repeats every interval with fresh batch images
    # and a caption, stays enabled, and records last_run_at.
    too_big = await api.post('/api/schedule', json={
        'kind': 'payment_screenshot', 'payment_template': 'all',
        'payment_batch': True, 'interval_minutes': 43201,
        'group_ids': ['-100']})
    assert too_big.status == 400
    iv_resp = await api.post('/api/schedule', json={
        'kind': 'payment_screenshot', 'payment_screenshot': True,
        'payment_template': 'all', 'payment_batch': True,
        'interval_minutes': 60, 'timezone': 'Asia/Kolkata',
        'text': 'Interval caption', 'group_ids': ['-100'],
        'verified_only': False, 'created_at': '2026-11-29T00:00:00+00:00'})
    assert iv_resp.status == 200
    iv_entry = (await iv_resp.json())['schedule']
    assert iv_entry['interval_minutes'] == 60
    assert iv_entry['payment_batch'] is True
    albums_before = len(bot.albums)
    await service.tick(datetime(2026, 11, 29, 0, 30, tzinfo=timezone.utc))
    assert len(bot.albums) == albums_before
    await service.tick(datetime(2026, 11, 29, 1, 0, tzinfo=timezone.utc))
    assert len(bot.albums) == albums_before + 1
    assert bot.albums[-1][0] == -100
    assert bot.albums[-1][1][0].caption == 'Interval caption'
    stored = next(s for s in await db.list_scheduled()
                  if s['id'] == iv_entry['id'])
    assert stored['enabled'] is True and stored['last_run_at']
    await service.tick(datetime(2026, 11, 29, 1, 30, tzinfo=timezone.utc))
    assert len(bot.albums) == albums_before + 1
    await service.tick(datetime(2026, 11, 29, 2, 0, tzinfo=timezone.utc))
    assert len(bot.albums) == albums_before + 2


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

    # explicit 0 minutes means indefinite: no until_date at all
    indef = await (await api.post(base, json={'action': 'mute', 'minutes': 0})).json()
    assert indef['ok'] is True
    kind, kwargs = api.moderation_calls[-1]
    assert kind == 'restrict_chat_member' and 'until_date' not in kwargs
    negative = await api.post(base, json={'action': 'mute', 'minutes': -5})
    assert negative.status == 400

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


async def test_schedule_default_timezone_is_kolkata(api, db):
    '''Schedules without an explicit timezone fire in Asia/Kolkata, not in
    the server's (UTC on Render) local time — a 16:01 IST schedule must not
    wait until 21:31 IST. Also covers the production app.py wiring of
    templates_coll into ScheduleService.'''
    from datetime import datetime, timezone

    from sirchatalot.broadcasts import ScheduleService
    from sirchatalot.groups import GroupStore

    await api.post('/api/groups', json={'chat_id': '-100', 'title': 'A'})

    class Bot:
        def __init__(self):
            self.messages = []

        async def send_message(self, **kwargs):
            self.messages.append(kwargs)
            return type('M', (), {'message_id': 3})()

    bot = Bot()
    service = ScheduleService(db, GroupStore(db), bot, admin_id=999)
    # 2026-11-26 10:31 UTC == 16:01 IST. Empty timezone => IST default.
    await db.save_scheduled({
        'id': 'ist1', 'hour': 16, 'minute': 1, 'date': '',
        'kind': 'text', 'text': 'IST hello', 'group_ids': ['-100'],
        'verified_only': False, 'enabled': True})
    await service.tick(datetime(2026, 11, 26, 10, 31, tzinfo=timezone.utc))
    assert any(m.get('text') == 'IST hello' for m in bot.messages), bot.messages

    # app.py must hand the templates collection to the production scheduler
    src = open('sirchatalot/app.py', encoding='utf-8').read()
    assert 'templates_coll=templates_coll' in src
    assert "db.collection('broadcast_templates')" in src


async def test_local_embeddings_disabled_on_render(monkeypatch):
    '''On Render (ephemeral disk) the local ONNX engine must not
    download its 79MB model on every boot: make_embeddings_engine
    returns the lexical-fallback engine instead.'''
    import pytest

    from sirchatalot.config import EmbeddingsConfig
    from sirchatalot.files.embeddings import (
        _DisabledEmbeddings, _local_embeddings_disabled,
        make_embeddings_engine)

    monkeypatch.setenv('RENDER', 'true')
    assert _local_embeddings_disabled() is True
    engine = make_embeddings_engine(EmbeddingsConfig(provider='local'))
    assert isinstance(engine, _DisabledEmbeddings)
    with pytest.raises(RuntimeError):
        await engine.get_embedding('hello')

    monkeypatch.delenv('RENDER', raising=False)
    monkeypatch.setenv('SIRCHATALOT_DISABLE_LOCAL_EMBEDDINGS', '1')
    assert _local_embeddings_disabled() is True
    engine = make_embeddings_engine(EmbeddingsConfig(provider='local'))
    assert isinstance(engine, _DisabledEmbeddings)


async def test_db_read_caches_cut_metadata_round_trips(db):
    '''get_meta/get_setting/list_scheduled are cached in-process so the
    scheduler tick and per-message settings reads do not hit Mongo on
    every call; writes update the cache immediately, and schedule
    mutations patch the cached list without a fresh query.'''
    import time

    await db.set_meta('bot_paused', '1')
    assert await db.get_meta('bot_paused') == '1'
    # mutate storage behind the cache's back: a cached read must still
    # serve the value without a round-trip until TTL expiry
    for doc in db._client['sirchatalot']['sirchatalot_meta'].docs:
        doc['value'] = '0'
    assert await db.get_meta('bot_paused') == '1'

    await db.set_setting('probe', {'a': 1})
    got = await db.get_setting('probe')
    assert got == {'a': 1}
    got['a'] = 99            # caller mutation must not poison the cache
    assert await db.get_setting('probe') == {'a': 1}

    # schedule list: first read populates the cache; a second read must
    # not re-query, and save/delete patch the cached list
    await db.save_scheduled({'id': 's1', 'hour': 9, 'minute': 0, 'enabled': True})
    first = await db.list_scheduled()
    assert [e['id'] for e in first] == ['s1']
    await db.save_scheduled({'id': 's1', 'hour': 10, 'minute': 30, 'enabled': True})
    assert (await db.list_scheduled())[0]['hour'] == 10
    await db.save_scheduled({'id': 's2', 'hour': 11, 'minute': 0, 'enabled': True})
    assert len(await db.list_scheduled()) == 2
    assert await db.delete_scheduled('s1') is True
    assert [e['id'] for e in await db.list_scheduled()] == ['s2']

    # TTL expiry forces a fresh read (storage now says bot_paused=0)
    db._meta_cache['bot_paused'] = ('1', time.monotonic() - 1)
    assert await db.get_meta('bot_paused') == '0'


async def test_broadcast_sends_use_generous_timeouts(api, db):
    '''Immediate + scheduled sends pass explicit generous timeouts:
    PTB's 5s write default makes photo uploads die with TimedOut on
    slow links (Render free tier), which is not retried.'''
    from io import BytesIO
    from types import SimpleNamespace

    from sirchatalot.broadcasts import BroadcastService, SEND_TIMEOUTS
    from sirchatalot.commands import ROLE_MASTER
    from sirchatalot.groups import GroupStore

    await api.post('/api/groups', json={'chat_id': '-100', 'title': 'A'})

    class Bot:
        def __init__(self):
            self.calls = []

        async def send_photo(self, **kwargs):
            self.calls.append(kwargs)
            return type('M', (), {'message_id': 7})()

    class Center:
        cfg = SimpleNamespace(
            telegram=SimpleNamespace(admin_id=999))

        async def role_for(self, actor_id):
            return ROLE_MASTER

    bot = Bot()
    service = BroadcastService(db, GroupStore(db), Center(), bot)
    result = await service.send(actor_id=999, kind='photo', text='hi',
                                group_ids=['-100'], media=BytesIO(b'x'))
    assert result['sent'] == 1, result
    assert bot.calls, 'send_photo was not called'
    sent_kwargs = bot.calls[0]
    assert sent_kwargs['write_timeout'] == SEND_TIMEOUTS['write_timeout'] == 60.0
    assert sent_kwargs['read_timeout'] == 60.0


async def test_broadcast_inline_buttons(api, db):
    '''Composer inline buttons validate, ride the immediate broadcast,
    persist on templates, and attach to template schedules.'''
    from datetime import datetime

    from sirchatalot.broadcasts import BroadcastService, ScheduleService
    from sirchatalot.groups import GroupStore

    # validation: only https/http/tg URL buttons with labels survive
    cleaned = BroadcastService.clean_inline_buttons([
        {'label': ' Join ', 'url': 'https://example.com/join'},
        {'label': 'Bad', 'url': 'javascript:alert(1)'},
        {'label': '', 'url': 'https://example.com/no-label'},
        {'label': 'No url', 'url': ''},
        {'label': 'Dup', 'url': 'https://example.com/join'},
        {'label': 'Group', 'url': 'tg://join?invite=abc'},
        {'label': 'Spaces', 'url': 'https://example.com/a b'},
    ])
    assert cleaned == [
        {'label': 'Join', 'url': 'https://example.com/join'},
        {'label': 'Group', 'url': 'tg://join?invite=abc'},
    ]
    markup = BroadcastService.inline_keyboard(cleaned)
    assert markup is not None
    rows = markup.inline_keyboard
    assert [[(b.text, b.url) for b in row] for row in rows] == [
        [('Join', 'https://example.com/join')],
        [('Group', 'tg://join?invite=abc')],
    ]
    assert BroadcastService.inline_keyboard([]) is None
    assert BroadcastService.clean_inline_buttons('nope') == []

    await api.post('/api/groups', json={'chat_id': '-100', 'title': 'A'})
    buttons = [
        {'label': 'Join us', 'url': 'https://example.com/join'},
        {'label': 'Channel', 'url': 'https://t.me/example'},
    ]

    # immediate broadcast carries the markup to Telegram
    api.moderation_calls.clear()
    sent = await (await api.post('/api/broadcasts', json={
        'actor_id': 999, 'kind': 'text', 'text': 'Hello buttons',
        'buttons': buttons, 'group_ids': ['-100']})).json()
    assert sent['ok'] is True and sent['sent'] == 1
    calls = [kw for kind, kw in api.moderation_calls if kind == 'send_message']
    assert len(calls) == 1
    assert 'reply_markup' in calls[0]
    kb = calls[0]['reply_markup'].inline_keyboard
    assert [[(b.text, b.url) for b in row] for row in kb] == [
        [('Join us', 'https://example.com/join')],
        [('Channel', 'https://t.me/example')],
    ]

    # template persists buttons; scheduling snapshots them onto the entry
    tpl = await (await api.post('/api/broadcast-templates', json={
        'name': 'Btn template', 'text': 'Template body', 'kind': 'text',
        'buttons': buttons})).json()
    assert tpl['template']['buttons'] == buttons
    tpl_id = tpl['template']['id']
    sched = await (await api.post('/api/schedule', json={
        'hour': 8, 'minute': 15, 'template_id': tpl_id,
        'group_ids': ['-100'], 'verified_only': False})).json()
    assert sched['schedule']['buttons'] == buttons

    class Bot:
        def __init__(self):
            self.messages = []

        async def send_message(self, **kwargs):
            self.messages.append(kwargs)
            return type('M', (), {'message_id': 11})()

    bot = Bot()
    service = ScheduleService(
        db, GroupStore(db), bot, admin_id=999,
        templates_coll=db.collection('broadcast_templates'))
    await service.tick(datetime(2026, 11, 26, 8, 15))
    assert len(bot.messages) == 1
    assert 'reply_markup' in bot.messages[0]
    kb2 = bot.messages[0]['reply_markup'].inline_keyboard
    assert [[(b.text, b.url) for b in row] for row in kb2] == [
        [('Join us', 'https://example.com/join')],
        [('Channel', 'https://t.me/example')],
    ]


async def test_broadcast_templates_and_media_schedule(api, db):
    '''Saved template CRUD (with staged media) + scheduling a template:
    media uploads once, file_id cached, later runs reuse it.'''    '''Saved template CRUD (with staged media) + scheduling a template:
    media uploads once, file_id cached, later runs reuse it.'''
    import base64
    from datetime import datetime

    from sirchatalot.broadcasts import ScheduleService
    from sirchatalot.groups import GroupStore

    await api.post('/api/groups', json={'chat_id': '-100', 'title': 'A'})
    await api.post('/api/groups', json={'chat_id': '-200', 'title': 'B'})

    # empty template rejected
    bad = await api.post('/api/broadcast-templates', json={'text': ''})
    assert bad.status == 400

    # text-only template
    t1 = await (await api.post('/api/broadcast-templates', json={
        'name': 'Morning text', 'text': 'Good morning!', 'kind': 'text'})).json()
    assert t1['ok'] and t1['template']['has_media'] is False
    assert t1['template']['name'] == 'Morning text'

    # media template via staged broadcast upload token
    raw = b'\x89PNG\r\n\x1a\n' + b'0' * 48
    up = await (await api.post('/api/broadcasts/upload', json={
        'filename': 'promo.png', 'content_type': 'image/png',
        'data': 'data:image/png;base64,' + base64.b64encode(raw).decode()})).json()
    assert up['ok'] and up['media_token']
    t2 = await (await api.post('/api/broadcast-templates', json={
        'name': 'Promo pic', 'text': 'Promo caption', 'kind': 'photo',
        'media_token': up['media_token']})).json()
    assert t2['ok'] and t2['template']['has_media'] is True
    assert t2['template']['kind'] == 'photo'
    tpl_id = t2['template']['id']

    # list hides media bytes; media endpoint serves them back
    listing = await (await api.get('/api/broadcast-templates')).json()
    assert len(listing['templates']) == 2
    assert all('media_data' not in t for t in listing['templates'])
    media = await api.get(f'/api/broadcast-templates/{tpl_id}/media')
    assert media.status == 200 and (await media.read()) == raw

    # schedule the media template daily at 09:30 to the two groups
    saved = await (await api.post('/api/schedule', json={
        'hour': 9, 'minute': 30, 'template_id': tpl_id,
        'group_ids': ['-100', '-200'], 'verified_only': False})).json()
    entry = saved['schedule']
    assert entry['template_id'] == tpl_id
    assert entry['template_name'] == 'Promo pic'
    assert entry['kind'] == 'photo' and entry['text'] == 'Promo caption'

    class Photo:
        file_id = 'cached-file-1'

    class Bot:
        def __init__(self):
            self.photos = []
            self.uploads = 0

        async def upload_file(self, chat_id=0, file=None):
            self.uploads += 1
            return Photo()

        async def send_photo(self, **kwargs):
            self.photos.append(kwargs)
            return type('M', (), {'message_id': 7})()

    bot = Bot()
    coll = db.collection('broadcast_templates')
    service = ScheduleService(db, GroupStore(db), bot, admin_id=999,
                              templates_coll=coll)
    await service.tick(datetime(2026, 11, 26, 9, 30))
    assert bot.uploads == 1
    assert len(bot.photos) == 2
    assert all(p['photo'] == 'cached-file-1' for p in bot.photos)
    assert all(p['caption'] == 'Promo caption' for p in bot.photos)
    # file_id cached on the schedule entry for reuse
    cached = await db.list_scheduled()
    mine = next(s for s in cached if s['id'] == entry['id'])
    assert mine['media'] == 'cached-file-1'
    assert mine['media_file_id'] == 'cached-file-1'
    # second day run reuses the cache, no re-upload
    await service.tick(datetime(2026, 11, 27, 9, 30))
    assert bot.uploads == 1
    assert len(bot.photos) == 4

    # unknown template id is rejected
    bad2 = await api.post('/api/schedule', json={
        'hour': 10, 'minute': 0, 'template_id': 'nope1234'})
    assert bad2.status == 404

    # update keeps media when none sent; clear_media drops it
    upd = await (await api.post('/api/broadcast-templates', json={
        'id': tpl_id, 'name': 'Promo pic 2', 'text': 'New caption',
        'kind': 'photo'})).json()
    assert upd['template']['name'] == 'Promo pic 2'
    assert upd['template']['has_media'] is True
    upd2 = await (await api.post('/api/broadcast-templates', json={
        'id': tpl_id, 'text': 'Text only now', 'clear_media': True})).json()
    assert upd2['template']['has_media'] is False
    assert upd2['template']['kind'] == 'text'

    gone = await (await api.delete(
        f'/api/broadcast-templates/{tpl_id}')).json()
    assert gone['deleted'] is True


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


async def test_schedule_timezone_grace_and_entry_isolation(api, db):
    from datetime import datetime, timezone
    await api.post('/api/groups', json={'chat_id': '-100', 'title': 'A'})
    await api.post('/api/groups', json={'chat_id': '-200', 'title': 'B'})
    bad_tz = await api.post('/api/schedule', json={
        'hour': 9, 'minute': 30, 'text': 'Bad zone', 'timezone': 'Mars/Olympus'})
    assert bad_tz.status == 400
    saved = await (await api.post('/api/schedule', json={
        'hour': 9, 'minute': 30, 'text': 'TZ post', 'timezone': 'Asia/Kolkata',
        'group_ids': ['-100'], 'verified_only': False})).json()
    assert saved['schedule']['timezone'] == 'Asia/Kolkata'
    # a broken entry (photo kind, bot has no send_photo) must not stop others
    await db.save_scheduled({'id': 'broken1', 'hour': 9, 'minute': 30,
                             'text': 'Broken', 'kind': 'photo', 'media': 'x',
                             'group_ids': ['-200'], 'timezone': 'Asia/Kolkata',
                             'enabled': True})
    await db.save_scheduled({'id': 'good2', 'hour': 9, 'minute': 30,
                             'text': 'After broken', 'group_ids': ['-200'],
                             'timezone': 'Asia/Kolkata',
                             'enabled': True})

    from sirchatalot.broadcasts import ScheduleService
    from sirchatalot.groups import GroupStore

    class Bot:
        def __init__(self):
            self.sent = []

        async def send_message(self, **kwargs):
            self.sent.append(kwargs)
            return type('M', (), {'message_id': 1})()

    bot = Bot()
    service = ScheduleService(db, GroupStore(db), bot)
    # 09:35 IST == 04:05 UTC: inside the 15-minute catch-up grace window
    await service.tick(datetime(2026, 11, 26, 4, 5, tzinfo=timezone.utc))
    texts = [m.get('text') for m in bot.sent]
    assert 'TZ post' in texts and 'After broken' in texts
    # dedupe: same window again sends nothing twice
    await service.tick(datetime(2026, 11, 26, 4, 6, tzinfo=timezone.utc))
    assert len(bot.sent) == 2
    # outside grace (16 minutes late for a daily entry) nothing fires
    await db.set_meta('bot_paused', '0')
    await service.tick(datetime(2026, 11, 27, 4, 16, tzinfo=timezone.utc))
    assert len(bot.sent) == 2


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
        ['["User prefers Bengali replies", "User prefers Bengali replies always", '
         '"User lives in Pune, email rahul@example.com or call 9812345678"]'])
    service = LearningService(persona, engine)
    service.collect(7, 'Please reply in Bengali only, English is hard for me',
                    'Thik hai, ekhon theke Banglay kotha bolbo', 'group:-100')
    # private turns are never queued: lessons are shared with every chat
    service.collect(7, 'I also want very short answers please',
                    'Obosshoi, chhoto kore bolbo', None)
    assert service.pending == 1
    assert await service.run_once() == 1
    learning = await persona.get_learning()
    assert [x['text'] for x in learning['lessons']] == [
        'Always answer briefly', 'User prefers Bengali replies']
    assert learning['lessons'][1]['source'] == 'auto'
    # the pass is recorded in the append-only history, newest first
    history = [doc async for doc in db.collection('learning_history').find({})]
    assert len(history) == 1
    assert history[0]['learned'] == ['User prefers Bengali replies']
    assert history[0]['count'] == 1 and history[0]['turns'] == 1
    # the same learning is not added twice on the next pass
    service.collect(7, 'Please reply in Bengali only please', 'ok', 'group:-100')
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
                    'Noted, winters are cold there', 'group:-5')
    assert await service.run_once() == 1
    learning = await persona.get_learning()
    # Global legacy lessons consolidate among themselves; the new lesson is
    # group-scoped and stays isolated for group:-5 only.
    assert [x['text'] for x in learning['lessons']] == [
        'Be brief', 'Be friendly', 'A brand new unique lesson about winter']
    assert learning['lessons'][-1]['scope'] == 'group:-5'
    assert len(engine.calls) == 2
    # Consolidated operator-authored lessons remain global in every prompt.
    block = await persona.prompt_block(scope='private')
    assert 'Be brief' in block and 'Be friendly' in block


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


async def test_training_capture_group_only_privacy_and_dedupe(db):
    from sirchatalot.learning_loop import LearningService
    persona = PersonaStore(db)
    service = LearningService(persona, _FakeLearningEngine([]))
    # private chats are never captured
    assert await service.capture_turn(
        1, 'hello there friend', 'hi reply text here', 'private') is None
    # private information is never captured, even from groups
    assert await service.capture_turn(
        7, 'My email is rahul@example.com, write to me',
        'Sure, will do that', 'group:-100') is None
    example_id = await service.capture_turn(
        7, 'Where is the workshop located?',
        'Our workshop is near Station Road.', 'group:-100')
    assert example_id
    # identical turn dedupes to the same example
    again = await service.capture_turn(
        7, 'Where is the workshop located?',
        'Our workshop is near Station Road.', 'group:-100')
    assert again == example_id
    docs = [doc async for doc in db.collection('training_examples').find({})]
    assert len(docs) == 1 and docs[0]['status'] == 'pending'
    # auto-capture off: nothing new is stored
    await db.set_meta('training_auto_capture', '0')
    assert await service.capture_turn(
        7, 'Another different question here?',
        'Another different answer here.', 'group:-100') is None
    assert await db.collection('training_examples').count_documents({}) == 1


async def test_prompt_block_includes_only_approved_training_examples(db):
    from datetime import datetime, timezone
    persona = PersonaStore(db)
    col = db.collection('training_examples')
    await col.insert_one({
        'id': 'train_a', 'user_id': 0, 'user_text': 'How do I reset it?',
        'model_reply': 'Go to Settings then Security.',
        'source': 'manual', 'status': 'approved',
        'created_at': datetime.now(timezone.utc)})
    await col.insert_one({
        'id': 'train_p', 'user_id': 0, 'user_text': 'Pending question here?',
        'model_reply': 'PENDINGREPLYXYZ',
        'source': 'manual', 'status': 'pending',
        'created_at': datetime.now(timezone.utc)})
    block = await persona.prompt_block(scope='private')
    assert 'Go to Settings then Security.' in block
    assert 'PENDINGREPLYXYZ' not in block


async def test_chat_turns_feed_training_capture(db):
    from tests.test_agent import text_result
    collected = []

    async def collector(*args):
        collected.append(args)

    manager, _ = make_manager(
        db, [text_result('Our workshop is near Station Road.')],
        persona=PersonaStore(db), training_collector=collector)
    outcome = await manager.process_text(
        3, 'Where is the workshop located?', scope='group:-5')
    assert outcome.text == 'Our workshop is near Station Road.'
    assert collected and collected[0][3] == 'group:-5'


async def test_schedule_ai_generated_text(api, db):
    await api.post('/api/groups', json={'chat_id': '-100', 'title': 'A'})
    await db.save_scheduled({
        'id': 'ai1', 'hour': 9, 'minute': 30, 'text': 'static fallback',
        'ai_prompt': 'Good morning motivation', 'group_ids': ['-100'],
        'verified_only': False, 'enabled': True})

    from sirchatalot.broadcasts import ScheduleService
    from sirchatalot.groups import GroupStore

    class Bot:
        def __init__(self):
            self.sent = []

        async def send_message(self, **kwargs):
            self.sent.append(kwargs)
            return type('M', (), {'message_id': 1})()

    bot = Bot()
    service = ScheduleService(db, GroupStore(db), bot,
                              engine=_FakeLearningEngine(['AI morning message!']))
    from datetime import datetime
    await service.tick(datetime(2026, 11, 26, 9, 30))
    assert [m.get('text') for m in bot.sent] == ['AI morning message!']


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


async def test_none_outcome_replies_in_jazmin_voice(db):
    '''Even if the chat layer ever returns None, the Telegram handler
    answers with the friendly Jazmin line — never a technical error
    and never silence.'''
    from sirchatalot.tg import handlers

    center, persona, groups, cfg = make_center(db)
    services = Services(cfg=cfg, db=db, registry=None, chat=None,
                        persona=persona, groups=groups, commands=center)
    update = FakeUpdate('hello', 42)
    await handlers._reply_outcome(update, FakeContext(services), None)
    assert update.message.replies == ['Mai thodi der me baat karti hoon...']
    assert handlers.GENERIC_ERROR == 'Mai thodi der me baat karti hoon...'


async def test_edited_message_update_does_not_crash_group_gate(db):
    '''Live regression: editing a photo caption in a group arrives as an
    edited_message update (update.message is None, effective_message set).
    The group gate used to crash with "'NoneType' object has no attribute
    'text'", and the bot replied "Sorry, something went wrong...".'''
    from sirchatalot.tg import handlers

    center, persona, groups, cfg = make_center(db)
    await groups.ensure_group(-1001, 'Inspiration Group')
    services = Services(cfg=cfg, db=db, registry=None, chat=None,
                        persona=persona, groups=groups, commands=center)
    update = FakeUpdate('edited caption @testbot', 42, chat_id=-1001,
                        chat_type='supergroup')
    update.message = None  # edited_message updates carry no .message
    update.effective_chat.title = 'Inspiration Group'
    update.effective_message.caption = None
    update.effective_message.photo = None
    allowed = await handlers._group_message_allowed(
        update, FakeContext(services), services)
    assert isinstance(allowed, bool)


def test_registered_handlers_ignore_edited_messages(db):
    '''Edited messages must never re-trigger handlers: PTB matches them via
    effective_message while update.message is None.'''
    from datetime import datetime, timezone

    from telegram import Chat, Message, PhotoSize, Update, User
    from telegram.ext import MessageHandler

    from sirchatalot.app import ConnectionWatchdog, build_application
    from sirchatalot.tg import handlers

    cfg = make_config(telegram={'token': '123456:test-token'})
    application = build_application(
        cfg, db, ConnectionWatchdog(cfg.telegram.network))
    chat = Chat(id=-1001, type='supergroup')
    user = User(id=42, first_name='Tester', is_bot=False)
    when = datetime.now(timezone.utc)
    text_msg = Message(message_id=1, date=when, chat=chat, from_user=user,
                       text='hello there')
    photo_msg = Message(message_id=2, date=when, chat=chat, from_user=user,
                        photo=[PhotoSize(file_id='f', file_unique_id='u',
                                         width=10, height=10)],
                        caption='edited caption')
    by_callback = {}
    for group_handlers in application.handlers.values():
        for handler in group_handlers:
            if isinstance(handler, MessageHandler):
                by_callback[getattr(handler.callback, '__name__', '')] = handler
    answer_handler = by_callback['answer']
    photo_handler = by_callback['process_image']
    assert not answer_handler.check_update(
        Update(update_id=1, edited_message=text_msg))
    assert answer_handler.check_update(Update(update_id=2, message=text_msg))
    assert not photo_handler.check_update(
        Update(update_id=3, edited_message=photo_msg))
    assert photo_handler.check_update(Update(update_id=4, message=photo_msg))
    assert handlers._effective_message(
        Update(update_id=5, edited_message=text_msg)) is text_msg


async def test_telegram_adapter_help_and_confirmation(db):
    from sirchatalot.tg import handlers

    center, persona, groups, cfg = make_center(db)
    services = Services(cfg=cfg, db=db, registry=None, chat=None,
                        persona=persona, groups=groups, commands=center)
    center.services = services

    update = FakeUpdate('/help', 42)
    await handlers.run_ishani_command(update, FakeContext(services))
    # Regular users are sent nothing for /help (admins only)
    assert not any('/start' in r for r in update.message.replies)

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


async def test_profile_decode_saves_description_and_prompt_uses_it(api, db, monkeypatch):
    '''DECODE PIC / SAVE stores the decoded profile and prompts with it.'''
    import base64
    import io

    from PIL import Image

    from sirchatalot.chat_manager import ChatManager
    description = 'A scenic sunset over hills with a glowing sun.'

    async def fake_describe(self, user_id, image_b64):
        assert image_b64
        return description

    monkeypatch.setattr(ChatManager, 'describe_profile_image', fake_describe)
    buf = io.BytesIO()
    Image.new('RGB', (32, 32), 'red').save(buf, format='PNG')
    data = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
    response = await api.post('/api/persona/profile-decode', json={'image': data})
    assert response.status == 200
    payload = await response.json()
    assert payload['profile_description'] == description
    assert payload['profile_image'].startswith('data:image/jpeg;base64,')
    persona = await (await api.get('/api/persona')).json()
    assert persona['persona']['profile_description'] == description
    assert persona['persona']['profile_image'].startswith('data:image/jpeg;base64,')
    prompt = await PersonaStore(db).prompt_block()
    assert 'Your profile photo' in prompt
    assert description in prompt
    assert 'ye mai hi hu' in prompt
    # Confirmation without an unsolicited feature list
    assert 'never repeat or paraphrase it unless' in prompt
    assert 'without listing appearance, clothing or background details' in prompt


async def test_profile_decode_storage_key_is_per_bot_and_versioned(api, db,
                                                                   monkeypatch):
    '''With Filebase storage configured, the profile object key is scoped
    to the active bot and the URL carries a content version — otherwise
    every bot shares one cached URL and a new picture never shows.'''
    import base64
    import io

    from PIL import Image

    from sirchatalot.chat_manager import ChatManager
    from sirchatalot.dashboard import DashboardServer

    stored = {}

    class FakeStorage:
        configured = True
        bucket = 'test-bucket'

        async def put_object(self, key, data, content_type):
            stored[key] = data
            return key

    async def fake_client(self):
        return FakeStorage()

    async def fake_describe(self, user_id, image_b64):
        return 'A decoded profile description.'

    monkeypatch.setattr(DashboardServer, '_media_storage_client', fake_client)
    monkeypatch.setattr(ChatManager, 'describe_profile_image', fake_describe)

    def png_data(color):
        buf = io.BytesIO()
        Image.new('RGB', (32, 32), color).save(buf, format='PNG')
        return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()

    r1 = await api.post('/api/persona/profile-decode',
                        json={'image': png_data('red')})
    assert r1.status == 200
    url1 = (await r1.json())['profile_image']
    assert 'profile%2Fprimary%2Fprofile.jpg' in url1 or \
        'profile/primary/profile.jpg' in url1
    assert '&v=' in url1
    assert list(stored) == ['profile/primary/profile.jpg']

    # A second, different picture gets a NEW versioned URL (no stale cache).
    r2 = await api.post('/api/persona/profile-decode',
                        json={'image': png_data('blue')})
    assert r2.status == 200
    url2 = (await r2.json())['profile_image']
    assert url2 != url1
    assert url2.rsplit('&v=', 1)[0] == url1.rsplit('&v=', 1)[0]


def test_profile_upload_ui_has_decode_button_no_explanation():
    '''Behaviour app: upload + Decode pic/save button, no explanation field.'''
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    assert 'id="profilePhoto" type="file" accept="image/*"' in html
    assert 'data-act="profile-decode"' in html
    assert '/api/persona/profile-decode' in html
    assert 'profileNote' not in html and 'profileExplanation' not in html
    assert 'id="profile_note"' not in html


async def test_media_index_records_mongo_and_filebase_locations(db):
    '''Media index: Telegram ids stored, Mongo/Filebase copies merged.'''
    entry = await db.record_media(
        user_id=42, file_type='video', file_size=12345678,
        file_id='telegram_file_id', file_unique_id='unique_file_id',
        location={'storage': 'mongodb', 'place': 'chat_history'})
    assert entry['file_id'] == 'telegram_file_id'
    assert entry['file_unique_id'] == 'unique_file_id'
    assert entry['file_type'] == 'video'
    assert entry['file_size'] == 12345678
    assert entry['user_id'] == 42
    assert [loc['storage'] for loc in entry['locations']] == ['mongodb']
    merged = await db.record_media(
        user_id=42, file_type='video', file_size=12345678,
        file_id='telegram_file_id', file_unique_id='unique_file_id',
        location={'storage': 'filebase', 'bucket': 'media-bucket',
                  'key': 'chat/clip.mp4'})
    assert {loc['storage'] for loc in merged['locations']} == {'mongodb', 'filebase'}
    mine = await db.list_media(user_id=42)
    assert [m['file_unique_id'] for m in mine] == ['unique_file_id']
    assert await db.list_media(user_id=999) == []


async def test_s3_storage_roundtrip_against_stub():
    '''Generic S3 client: signed put/get/delete + bucket create/head/list.'''
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from sirchatalot.storage import S3Storage

    objects = {}
    buckets = set()
    seen_auth = []

    async def list_buckets(request):
        seen_auth.append(request.headers.get('Authorization', ''))
        body = ('<?xml version="1.0" encoding="UTF-8"?>'
                '<ListAllMyBucketsResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
                '<Owner><ID>owner</ID></Owner><Buckets>'
                + ''.join(f'<Bucket><Name>{b}</Name></Bucket>' for b in sorted(buckets))
                + '</Buckets></ListAllMyBucketsResult>')
        return web.Response(text=body, content_type='application/xml')

    async def create_bucket(request):
        buckets.add(request.match_info['bucket'])
        return web.Response(status=200)

    async def head_bucket(request):
        bucket = request.match_info['bucket']
        return web.Response(status=200 if bucket in buckets else 404)

    async def put_object(request):
        seen_auth.append(request.headers.get('Authorization', ''))
        objects[(request.match_info['bucket'], request.match_info['key'])] = await request.read()
        return web.Response(status=200)

    async def get_object(request):
        data = objects.get((request.match_info['bucket'], request.match_info['key']))
        return web.Response(body=data) if data is not None else web.Response(status=404)

    async def delete_object(request):
        objects.pop((request.match_info['bucket'], request.match_info['key']), None)
        return web.Response(status=204)

    app = web.Application()
    app.router.add_get('/', list_buckets)
    app.router.add_put('/{bucket}', create_bucket)
    app.router.add_head('/{bucket}', head_bucket)
    app.router.add_put('/{bucket}/{key:.*}', put_object)
    app.router.add_get('/{bucket}/{key:.*}', get_object)
    app.router.add_delete('/{bucket}/{key:.*}', delete_object)

    async with TestServer(app) as server:
        endpoint = f'http://127.0.0.1:{server.port}'
        client = S3Storage(endpoint, 'AKIDEXAMPLE', 'secretkey',
                           region='auto', bucket='media-bucket')
        result = await client.test_connection()
        assert result['ok'] is True and result['created_bucket'] is True
        assert result['buckets'] == []
        await client.put_object('a/b.jpg', b'jpeg-bytes', 'image/jpeg')
        assert await client.get_object('a/b.jpg') == b'jpeg-bytes'
        assert await client.list_buckets() == ['media-bucket']
        await client.delete_object('a/b.jpg')
        assert all(auth.startswith('AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/')
                   for auth in seen_auth)


async def test_storage_api_masks_secret(api, db):
    '''Saved S3 secret is encrypted at rest and never returned by the API.'''
    from sirchatalot.dashboard import load_overrides
    body = {'endpoint': 'https://s3.filebase.io', 'region': 'auto',
            'bucket': 'media-bucket', 'access_key_id': 'AKIDEXAMPLE',
            'secret_access_key': 'topsecretvalue'}
    response = await api.post('/api/storage', json=body)
    assert response.status == 200
    saved_text = await (await api.get('/api/storage')).text()
    assert 'topsecretvalue' not in saved_text
    data = await (await api.get('/api/storage')).json()
    assert data['storage']['configured'] is True
    assert data['storage']['secret_access_key_set'] is True
    assert data['storage']['bucket'] == 'media-bucket'
    overrides = await load_overrides(db)
    assert overrides['media_storage']['secret_access_key'] != 'topsecretvalue'


def _stub_s3_app():
    from aiohttp import web

    objects = {}
    buckets = set()

    async def list_buckets(request):
        body = ('<?xml version="1.0"?><ListAllMyBucketsResult>'
                '<Buckets>' + ''.join(
                    f'<Bucket><Name>{b}</Name></Bucket>' for b in sorted(buckets))
                + '</Buckets></ListAllMyBucketsResult>')
        return web.Response(text=body, content_type='application/xml')

    async def create_bucket(request):
        buckets.add(request.match_info['bucket'])
        return web.Response(status=200)

    async def head_bucket(request):
        return web.Response(
            status=200 if request.match_info['bucket'] in buckets else 404)

    async def put_object(request):
        objects[(request.match_info['bucket'], request.match_info['key'])] = await request.read()
        return web.Response(status=200)

    async def get_object(request):
        data = objects.get((request.match_info['bucket'], request.match_info['key']))
        return web.Response(body=data) if data is not None else web.Response(status=404)

    async def delete_object(request):
        objects.pop((request.match_info['bucket'], request.match_info['key']), None)
        return web.Response(status=204)

    app = web.Application()
    app.router.add_get('/', list_buckets)
    app.router.add_put('/{bucket}', create_bucket)
    app.router.add_head('/{bucket}', head_bucket)
    app.router.add_put('/{bucket}/{key:.*}', put_object)
    app.router.add_get('/{bucket}/{key:.*}', get_object)
    app.router.add_delete('/{bucket}/{key:.*}', delete_object)
    return app, objects, buckets


async def test_document_goes_to_s3_when_configured(db, monkeypatch):
    '''put_document prefers Filebase/S3; Mongo only keeps the registry.'''
    from aiohttp.test_utils import TestServer

    from sirchatalot.storage import S3Storage
    app, objects, buckets = _stub_s3_app()
    async with TestServer(app) as server:
        endpoint = f'http://127.0.0.1:{server.port}'
        client = S3Storage(endpoint, 'AKID', 'secret', bucket='media-bucket')
        buckets.add('media-bucket')

        async def fake_load_client(_db):
            return client

        monkeypatch.setattr('sirchatalot.storage.load_client', fake_load_client)
        blob = await db.put_document('42', 'note.txt', b'hello storage',
                                     content_type='text/plain')
        assert str(blob).startswith('s3:media-bucket/documents/42/note.txt')
        assert objects[('media-bucket', 'documents/42/note.txt')] == b'hello storage'
        assert await db.get_document('42', 'note.txt') == b'hello storage'
        assert await db.delete_document('42', 'note.txt') is True
        assert ('media-bucket', 'documents/42/note.txt') not in objects


async def test_chat_image_stored_as_s3_ref_and_expanded(db, monkeypatch):
    '''Chat photos live in Filebase; history keeps s3:// refs, model gets data.'''
    import base64
    import io

    from aiohttp.test_utils import TestServer
    from PIL import Image

    from sirchatalot.storage import S3Storage
    app, objects, buckets = _stub_s3_app()
    buckets.add('media-bucket')
    buf = io.BytesIO()
    Image.new('RGB', (16, 16), 'red').save(buf, format='JPEG')
    jpeg_b64 = base64.b64encode(buf.getvalue()).decode()
    async with TestServer(app) as server:
        endpoint = f'http://127.0.0.1:{server.port}'
        client = S3Storage(endpoint, 'AKID', 'secret', bucket='media-bucket')

        async def fake_load_client(_db):
            return client

        monkeypatch.setattr('sirchatalot.storage.load_client', fake_load_client)
        manager, _registry = make_manager(db, [], cfg=make_config())
        assert await manager.add_image(42, jpeg_b64, file_id='tgfile',
                                       file_unique_id='tguniq', file_size=999)
        history = await db.get_history(42)
        urls = [p['image_url']['url'] for m in history
                if isinstance(m.get('content'), list)
                for p in m['content']
                if isinstance(p, dict) and p.get('type') == 'image_url']
        assert urls and urls[-1].startswith('s3://media-bucket/chat/42/')
        assert 'data:image' not in urls[-1]  # bytes are not in Mongo history
        recorded = await db.list_media(user_id=42)
        assert recorded and recorded[0]['file_unique_id'] == 'tguniq'
        assert recorded[0]['locations'][0]['storage'] == 'filebase'
        expanded, ref_map = await manager._expand_media_refs(history)
        expanded_urls = [p['image_url']['url'] for m in expanded
                         if isinstance(m.get('content'), list)
                         for p in m['content']
                         if isinstance(p, dict) and p.get('type') == 'image_url']
        assert expanded_urls[-1].startswith('data:image/jpeg;base64,')
        manager._restore_media_refs(expanded, ref_map)
        restored_urls = [p['image_url']['url'] for m in expanded
                         if isinstance(m.get('content'), list)
                         for p in m['content']
                         if isinstance(p, dict) and p.get('type') == 'image_url']
        assert restored_urls[-1].startswith('s3://media-bucket/chat/42/')


async def test_storage_object_proxy_streams_from_bucket(api, monkeypatch):
    '''GET /api/storage/object streams bytes from the configured bucket.'''
    from aiohttp.test_utils import TestServer

    from sirchatalot.storage import S3Storage
    app, _objects, buckets = _stub_s3_app()
    buckets.add('media-bucket')
    async with TestServer(app) as server:
        client = S3Storage(f'http://127.0.0.1:{server.port}', 'AKID', 'secret',
                           bucket='media-bucket')
        await client.put_object('docs/hello.txt', b'hello storage', 'text/plain')

        async def fake_client(self, body=None):
            return client

        monkeypatch.setattr(DashboardServer, '_media_storage_client', fake_client)
        response = await api.get(
            '/api/storage/object?bucket=media-bucket&key=docs/hello.txt')
        assert response.status == 200
        assert await response.text() == 'hello storage'
        missing = await api.get(
            '/api/storage/object?bucket=media-bucket&key=nope.txt')
        assert missing.status == 404


async def test_storage_object_profile_keys_are_bot_scoped(api, monkeypatch):
    '''Profile pictures are per-bot: only the active bot's own
    profile/<bot>/profile.jpg key serves; other bots' keys and the
    legacy shared profile/profile.jpg key return 404.'''
    from aiohttp.test_utils import TestServer

    from sirchatalot.storage import S3Storage
    app, _objects, buckets = _stub_s3_app()
    buckets.add('media-bucket')
    async with TestServer(app) as server:
        client = S3Storage(f'http://127.0.0.1:{server.port}', 'AKID', 'secret',
                           bucket='media-bucket')
        await client.put_object('profile/primary/profile.jpg', b'primary pic', 'image/jpeg')
        await client.put_object('profile/otherbot/profile.jpg', b'other pic', 'image/jpeg')
        await client.put_object('profile/profile.jpg', b'legacy shared', 'image/jpeg')

        async def fake_client(self, body=None):
            return client

        monkeypatch.setattr(DashboardServer, '_media_storage_client', fake_client)
        own = await api.get(
            '/api/storage/object?bucket=media-bucket&key=profile/primary/profile.jpg')
        assert own.status == 200
        assert await own.read() == b'primary pic'
        other = await api.get(
            '/api/storage/object?bucket=media-bucket&key=profile/otherbot/profile.jpg')
        assert other.status == 404
        legacy = await api.get(
            '/api/storage/object?bucket=media-bucket&key=profile/profile.jpg')
        assert legacy.status == 404


def test_telegram_reply_context_extraction():
    '''Telegram replies carry role, quoted text and the quoted date.'''
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from sirchatalot.tg.handlers import _reply_context
    quoted = SimpleNamespace(
        text='purani baat', caption=None, photo=None, document=None,
        voice=None, video=None, video_note=None, sticker=None,
        from_user=SimpleNamespace(is_bot=True),
        date=datetime(2026, 12, 11, 10, 30, tzinfo=timezone.utc))
    update = SimpleNamespace(message=SimpleNamespace(reply_to_message=quoted))
    ctx = _reply_context(update)
    assert ctx['role'] == 'assistant'
    assert ctx['text'] == 'purani baat'
    assert ctx['ts'].startswith('2026-12-11T10:30')
    # No reply -> None; photo reply falls back to a placeholder label
    plain = SimpleNamespace(message=SimpleNamespace(reply_to_message=None))
    assert _reply_context(plain) is None
    photo_update = SimpleNamespace(message=SimpleNamespace(reply_to_message=SimpleNamespace(
        text=None, caption='look', photo=[object()], document=None, voice=None,
        video=None, video_note=None, sticker=None,
        from_user=SimpleNamespace(is_bot=False), date=None)))
    photo_ctx = _reply_context(photo_update)
    assert photo_ctx['role'] == 'user' and photo_ctx['text'] == 'look'


async def test_my_chat_member_promotion_auto_registers_group(monkeypatch):
    '''Bot's own admin promotion (my_chat_member) registers the group.'''
    from types import SimpleNamespace

    import sirchatalot.tg.handlers as handlers

    ensured = []

    async def ensure_group(chat_id, title=None):
        ensured.append((chat_id, title))
        return {}

    async def render_welcome(*args, **kwargs):
        return ''

    services = SimpleNamespace(groups=SimpleNamespace(
        ensure_group=ensure_group, render_welcome=render_welcome))
    monkeypatch.setattr(handlers, 'get_services', lambda context: services)
    sent = []

    async def send_message(*args, **kwargs):
        sent.append((args, kwargs))

    context = SimpleNamespace(bot=SimpleNamespace(
        username='Jazzudi_bot', send_message=send_message))
    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=-1005305134356, title='Insprition Group',
                                       type='supergroup'),
        chat_member=None,
        my_chat_member=SimpleNamespace(
            old_chat_member=SimpleNamespace(status='member'),
            new_chat_member=SimpleNamespace(
                status='administrator',
                user=SimpleNamespace(is_bot=True, first_name='Jazmin',
                                     username='Jazzudi_bot'))))
    await handlers.chat_member(update, context)
    assert ensured == [(-1005305134356, 'Insprition Group')]
    assert sent == []  # no welcome message for the bot itself


async def test_group_membership_left_and_reactivation(db):
    '''mark_membership: absent -> left (hidden everywhere), back -> active.'''
    store = GroupStore(db)
    await store.register('-1001', title='G1', verified=True)
    rec = await store.mark_membership('-1001', False, member_status='kicked')
    assert rec['status'] == 'left' and rec['left_at'] and rec['last_checked_at']
    assert await store.list_groups(active_only=True) == []
    assert await store.visible_group_ids(999, 999) == []
    rec = await store.mark_membership(
        '-1001', True, title='G1 renamed', member_status='administrator')
    assert rec['status'] == 'active' and rec['title'] == 'G1 renamed'
    assert rec['bot_member_status'] == 'administrator' and rec['left_at'] is None
    # Live activity from a left group also reactivates it via ensure_group.
    await store.mark_membership('-1001', False)
    rec = await store.ensure_group('-1001')
    assert rec['status'] == 'active'


async def test_my_chat_member_kick_marks_group_left(monkeypatch):
    '''Bot kicked (my_chat_member -> kicked) marks the group left, no welcome.'''
    from types import SimpleNamespace

    import sirchatalot.tg.handlers as handlers

    marks = []

    async def mark_membership(chat_id, present, title='', member_status=''):
        marks.append((chat_id, present, member_status))
        return {}

    async def ensure_group(*args, **kwargs):
        raise AssertionError('ensure_group must not run for a self-kick')

    services = SimpleNamespace(groups=SimpleNamespace(
        mark_membership=mark_membership, ensure_group=ensure_group))
    monkeypatch.setattr(handlers, 'get_services', lambda context: services)
    sent = []

    async def send_message(*args, **kwargs):
        sent.append((args, kwargs))

    context = SimpleNamespace(bot=SimpleNamespace(
        username='Jazzudi_bot', send_message=send_message))
    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=-1001, title='G', type='supergroup'),
        chat_member=None,
        my_chat_member=SimpleNamespace(
            old_chat_member=SimpleNamespace(status='member'),
            new_chat_member=SimpleNamespace(
                status='kicked',
                user=SimpleNamespace(is_bot=True, first_name='Bot',
                                     username='Jazzudi_bot'))))
    await handlers.chat_member(update, context)
    assert marks == [(-1001, False, 'kicked')]
    assert sent == []


def _stub_membership(bot, outcomes, title='Renamed'):
    '''Give the fake bot get_me/get_chat_member/get_chat with canned answers.'''
    async def get_me():
        return type('U', (), {'id': 777001})()

    async def get_chat_member(chat_id, user_id):
        assert user_id == 777001
        outcome = outcomes[int(chat_id)]
        if isinstance(outcome, Exception):
            raise outcome
        return type('M', (), {'status': outcome})()

    async def get_chat(chat_id):
        return type('C', (), {'title': title})()

    bot.get_me = get_me
    bot.get_chat_member = get_chat_member
    bot.get_chat = get_chat


async def test_dashboard_group_refresh_syncs_membership(api, db):
    '''POST /api/groups-refresh: present kept, gone -> left, flaky untouched.'''
    from telegram.error import BadRequest

    store = GroupStore(db)
    await store.register('-1001', title='Current', verified=True)
    await store.register('-1002', title='Stale', verified=True)
    await store.register('-1003', title='Flaky', verified=True)
    _stub_membership(api.fake_bot, {
        -1001: 'administrator',
        -1002: BadRequest('Bad Request: chat not found'),
        -1003: RuntimeError('network down'),
    }, title='Current renamed')
    resp = await api.post('/api/groups-refresh', json={})
    assert resp.status == 200
    data = await resp.json()
    assert (data['checked'], data['present'], data['removed'],
            data['errors']) == (3, 1, 1, 1)
    current = await store.get_group('-1001')
    assert current['status'] == 'verified'
    assert current['title'] == 'Current renamed'
    assert current['bot_member_status'] == 'administrator'
    assert (await store.get_group('-1002'))['status'] == 'left'
    # Transient/network failure must not mark a group as removed.
    assert (await store.get_group('-1003'))['status'] == 'verified'
    # No success stamp while checks failed, so the next load retries.
    assert await db.get_meta('groups_last_sync') is None


async def test_dashboard_groups_auto_syncs_when_stale(api, db):
    '''GET /api/groups auto-refreshes membership in the background when stale.'''
    import asyncio

    from telegram.error import BadRequest

    store = GroupStore(db)
    await store.register('-2001', title='Here', verified=True)
    await store.register('-2002', title='Gone', verified=True)
    _stub_membership(api.fake_bot, {
        -2001: 'member',
        -2002: BadRequest('Bad Request: chat not found'),
    }, title='Here')
    data = await (await api.get('/api/groups')).json()
    assert data['syncing'] is True
    for _ in range(60):
        if not data['syncing'] and data.get('last_group_sync'):
            break
        await asyncio.sleep(0.1)
        data = await (await api.get('/api/groups')).json()
    assert data.get('last_group_sync')
    assert (await store.get_group('-2001'))['bot_member_status'] == 'member'
    assert (await store.get_group('-2002'))['status'] == 'left'


async def test_group_migration_consolidates_records_and_hides_old(db):
    '''Upgraded group: old basic-group record becomes hidden/left with
    migrated_to, while settings/owners/members carry over to the supergroup.'''
    store = GroupStore(db)
    await store.register('-5394954979', title='Spurs', owner_id=555,
                         verified=True)
    await store.update_settings('-5394954979', {
        'name': 'Spurs Live', 'group_mode': 'all_except_admins'})
    await store.add_member('-5394954979', 111)
    await store.register('-1006063495447', title='Spurs', verified=False)
    await store.add_member('-1006063495447', 222)
    moved = await store.migrate_group('-5394954979', '-1006063495447')
    assert moved['chat_id'] == '-1006063495447'
    assert moved['status'] == 'active' and 'owner_ids' in moved
    assert moved['settings']['group_mode'] == 'all_except_admins'
    assert moved['owner_ids'] == [555]
    assert 111 in moved['member_ids'] and 222 in moved['member_ids']
    old = await store.get_group('-5394954979')
    assert old['status'] == 'left' and old['migrated_to'] == '-1006063495447'
    active = await store.list_groups(active_only=True)
    assert [str(r['chat_id']) for r in active] == ['-1006063495447']
    # Old chat id can never resurrect itself from stale activity/checks.
    assert (await store.ensure_group('-5394954979'))['status'] == 'left'
    checked = await store.mark_membership('-5394954979', True)
    assert checked['status'] == 'left'
    assert len(await store.list_groups(active_only=True)) == 1


async def test_dashboard_group_refresh_detects_migration(api, db):
    '''A ChatMigrated / changed chat id response consolidates the old record
    and leaves only the supergroup active in the connected list.'''
    from telegram.error import ChatMigrated

    store = GroupStore(db)
    await store.register('-5394954979', title='Spurs', verified=True)
    await store.register('-1006063495447', title='Spurs', verified=True)
    _stub_membership(api.fake_bot, {
        -5394954979: ChatMigrated(-1006063495447),
        -1006063495447: 'administrator',
    }, title='Spurs')
    resp = await api.post('/api/groups-refresh', json={})
    assert resp.status == 200
    data = await resp.json()
    assert data['errors'] == 0 and data['present'] == 1
    old = await store.get_group('-5394954979')
    assert old['status'] == 'left'
    assert old['migrated_to'] == '-1006063495447'
    assert [str(g['chat_id']) for g in await store.list_groups(
        active_only=True)] == ['-1006063495447']


async def test_dashboard_group_refresh_detects_migration_via_get_chat(api, db):
    '''If getChat returns the supergroup id for the old basic-group id, the
    old record is migrated even when getChatMember still answers present.'''
    store = GroupStore(db)
    await store.register('-5394954979', title='Spurs', verified=True)

    async def get_me():
        return type('U', (), {'id': 777001})()

    async def get_chat_member(chat_id, user_id):
        return type('M', (), {'status': 'administrator'})()

    async def get_chat(chat_id):
        return type('C', (), {
            'id': -1006063495447, 'title': 'Spurs'})()

    api.fake_bot.get_me = get_me
    api.fake_bot.get_chat_member = get_chat_member
    api.fake_bot.get_chat = get_chat
    resp = await api.post('/api/groups-refresh', json={})
    assert resp.status == 200
    data = await resp.json()
    assert data['errors'] == 0 and data['present'] == 1
    old = await store.get_group('-5394954979')
    assert old['status'] == 'left'
    assert old['migrated_to'] == '-1006063495447'
    active = await store.list_groups(active_only=True)
    assert [str(g['chat_id']) for g in active] == ['-1006063495447']
    assert active[0]['status'] == 'active'


async def test_dashboard_group_refresh_detects_migration_via_member_count(api, db):
    '''Telegram keeps answering getChat/getChatMember for an upgraded basic
    group id; getChatMemberCount raises ChatMigrated with the supergroup id.
    Refresh must consolidate the record and leave only the supergroup active.'''
    from telegram.error import ChatMigrated

    store = GroupStore(db)
    await store.register('-5394954979', title='Spurs', verified=True)
    await store.register('-1006063495447', title='Spurs', verified=True)

    async def get_me():
        return type('U', (), {'id': 777001})()

    async def get_chat_member(chat_id, user_id):
        return type('M', (), {'status': 'administrator'})()

    async def get_chat(chat_id):
        return type('C', (), {
            'id': int(chat_id), 'title': 'Spurs'})()

    async def get_chat_member_count(chat_id):
        if int(chat_id) == -5394954979:
            raise ChatMigrated(-1006063495447)
        return 291

    api.fake_bot.get_me = get_me
    api.fake_bot.get_chat_member = get_chat_member
    api.fake_bot.get_chat = get_chat
    api.fake_bot.get_chat_member_count = get_chat_member_count
    resp = await api.post('/api/groups-refresh', json={})
    assert resp.status == 200
    data = await resp.json()
    assert data['errors'] == 0 and data['present'] == 1 and data['removed'] == 1
    old = await store.get_group('-5394954979')
    assert old['status'] == 'left'
    assert old['migrated_to'] == '-1006063495447'
    active = await store.list_groups(active_only=True)
    assert [str(g['chat_id']) for g in active] == ['-1006063495447']
    assert active[0]['status'] == 'active'


async def test_broadcast_follows_migration_without_duplicate(api, db):
    '''Broadcast to a migrated group redirects to the supergroup, updates the
    store, and sending both old+new targets delivers only one message.'''
    from types import SimpleNamespace

    from sirchatalot.broadcasts import BroadcastService
    from telegram.error import ChatMigrated

    store = GroupStore(db)
    await store.register('-5394954979', title='Spurs', verified=True)
    await store.register('-1006063495447', title='Spurs', verified=True)
    center, persona, groups, cfg = make_center(db)
    calls = []

    class Bot:
        async def send_message(self, chat_id=None, text=None, **kwargs):
            calls.append(chat_id)
            if int(chat_id) == -5394954979:
                raise ChatMigrated(-1006063495447)
            return SimpleNamespace(message_id=77)

    svc = BroadcastService(db, groups, center, Bot())
    result = await svc.send(
        actor_id=999, kind='text', text='hi',
        group_ids=['-5394954979', '-1006063495447'], audience='groups')
    assert result['sent'] == 1 and result['failed'] == 0
    assert calls == [-5394954979, -1006063495447]
    assert len(result['results']) == 1
    assert result['results'][0]['target'] == '-1006063495447'
    old = await store.get_group('-5394954979')
    assert old['status'] == 'left'
    assert old['migrated_to'] == '-1006063495447'
    assert [str(g['chat_id']) for g in await store.list_groups(
        active_only=True)] == ['-1006063495447']


def test_dashboard_group_refresh_ui_present():
    '''Audience groups: refresh button, removed toggle, active-only counts.'''
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    for marker in ("data-act=\"groups-refresh\"", "id=\"audShowRemoved\"",
                   "refreshGroups", "'/api/groups-refresh'", 'activeGroups()',
                   "v==='left'?'red'"):
        assert marker in html, marker


def test_dashboard_autosave_ui_present():
    '''Toggles/forms autosave quietly so refresh never reverts them.'''
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    for marker in ('queueAutosave', 'saveGroupQuiet', 'saveDefaultsQuiet',
                   'state.openGroupId', "addEventListener('input'",
                   'BC_DRAFT_KEY', 'SCH_DRAFT_KEY', 'loadSchDraft()',
                   'saveIdentity(quiet=false)', 'saveBehaviour(quiet=false)',
                   'saveLearning(quiet=false)', 'saveRuntime(quiet=false)',
                   'saveTelegram(quiet=false)', "startsWith('g_')",
                   "startsWith('f_')"):
        assert marker in html, marker


async def test_dashboard_behaviour_toggle_persists(api):
    '''A behaviour toggle saved via the API survives a fresh GET (refresh).'''
    resp = await api.post('/api/persona', json={
        'behaviour': {'ignore_bots': True, 'reply_mode': 'all'}})
    assert resp.status == 200
    data = await (await api.get('/api/persona')).json()
    assert data['behaviour']['ignore_bots'] is True
    assert data['behaviour']['reply_mode'] == 'all'


async def test_dashboard_chat_sessions_crud_and_isolation(api, db):
    '''Sessions: main (legacy) always exists; each session's history is
    fully separate; delete removes only that session's memory.'''
    data = await (await api.get('/api/chat/sessions')).json()
    assert data['ok'] and data['sessions']
    main = [s for s in data['sessions'] if s['id'] == 'main']
    assert main and main[0]['is_default'] is True

    created = await (await api.post(
        '/api/chat/sessions', json={'template': 'prompt'})).json()
    sid = created['session']['id']
    assert created['session']['title'] == 'Prompt template'
    assert created['session']['template'] == 'prompt'
    assert created['session']['message_count'] == 0

    renamed = await (await api.post(
        f'/api/chat/sessions/{sid}/rename',
        json={'title': 'My template'})).json()
    assert renamed['session']['title'] == 'My template'

    await db.save_history(-999, [{'role': 'user', 'content': 'main hello'}])
    await db.save_history(
        -999, [{'role': 'user', 'content': 'session hello'}],
        scope=f'session:{sid}')
    main_msgs = await (await api.get('/api/chat')).json()
    sess_msgs = await (await api.get(f'/api/chat?session={sid}')).json()
    assert [m['text'] for m in main_msgs['messages']] == ['main hello']
    assert [m['text'] for m in sess_msgs['messages']] == ['session hello']
    assert sess_msgs['session_id'] == sid
    assert (await api.get('/api/chat?session=nope123')).status == 404

    deleted = await (await api.delete(
        f'/api/chat/sessions/{sid}')).json()
    assert deleted['deleted'] == sid
    assert await db.get_history(-999, scope=f'session:{sid}') is None
    assert (await db.get_history(-999))[0]['content'] == 'main hello'


async def test_chat_undo_and_delete_respect_scope(db):
    '''ChatManager undo/delete_chat operate on the requested session only.'''
    manager, _ = make_manager(db, [])
    await db.save_history(-999, [
        {'role': 'user', 'content': 'a'},
        {'role': 'assistant', 'content': 'b'}])
    await db.save_history(-999, [
        {'role': 'user', 'content': 'x'},
        {'role': 'assistant', 'content': 'y'}], scope='session:abc')
    assert await manager.undo(-999, scope='session:abc') is True
    assert await db.get_history(-999, scope='session:abc') == []
    assert len(await db.get_history(-999)) == 2
    assert await manager.delete_chat(-999, scope='session:abc')
    assert len(await db.get_history(-999)) == 2


def test_dashboard_chat_sessions_ui_present():
    '''Chat card: sessions panel, new/template/rename/delete affordances.'''
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    for marker in ('id="sessionsPanel"', 'id="chatSessionTitle"',
                   'data-act="sessions-toggle"', 'data-act="session-new"',
                   'data-act="session-template"', 'data-act="session-delete"',
                   'data-act="session-rename"', 'createSession',
                   'deleteSession', 'SESSION_TEMPLATES',
                   'session_id:state.chatSessionId'):
        assert marker in html, marker


def test_dashboard_broadcast_is_overlay_not_composer_card():
    '''Broadcast lives in an overlay (opened from chat / Use in broadcast);
    the old composer card and chat draft panel are gone entirely, the chat
    card is full width and sessions open as a left sidebar.'''
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    for marker in ('id="bcOverlay"',
                   'data-act="broadcast-close"', 'openBroadcast()',
                   'closeBroadcast()', 'id="sessionsScrim"',
                   'data-act="sessions-close"', '.sessions-panel{position:absolute'):
        assert marker in html, marker
    for gone in ('draftPanel', 'draft-toggle', 'toggleDraft', 'composerBox',
                 'id="composerBox"'):
        assert gone not in html, gone
    # exactly one broadcast textarea/media box, inside the overlay
    assert html.count('id="bcText"') == 1
    assert html.count('id="bcMediaBox"') == 1
    overlay = html[html.index('id="bcOverlay"'):]
    assert 'id="bcText"' in overlay
    # Media sits above the message textarea in the overlay's left column
    assert overlay.index('id="bcMediaBox"') < overlay.index('id="bcText"')
    # Broadcast hub: Add as Template button under the textarea
    assert 'Add as Template' in overlay
    assert 'data-act="bc-save-template"' in overlay
    assert 'id="bcTemplateName"' in overlay
    # AI-brief/generation block deleted from the overlay entirely
    for gone in ('id="aiTopic"', 'data-act="bc-gen"', 'data-act="use-last"',
                 'generateDraft', 'aiImageNote'):
        assert gone not in html, gone
    assert 'id="bcPicks"' in overlay
    # Use in broadcast (fillComposer) opens the overlay
    assert 'openBroadcast();' in html[html.index('function fillComposer'):html.index('async function generatePromptPatch')]


def test_dashboard_broadcast_hub_tabs_and_templates():
    '''Broadcast page has a tab switch (Broadcast / Saved Templates /
    Automation) inside the page header; Automation moved out of the
    sidebar into the hub, and templates can be scheduled from Automation.'''
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    for marker in ('bcHubTabsHtml', 'bc-hub-tabs', 'bcHubTabsSlot',
                   "data-act=\"bc-hub\"",
                   'Saved Templates', 'renderBroadcastTemplates',
                   '/api/broadcast-templates', 'saveCurrentAsTemplate',
                   'useBroadcastTemplate', 'renderScheduleFromTemplate',
                   'id="schTemplate"', 'template_id', 'loadTemplates'):
        assert marker in html, marker
    # Tabs live in the broadcast header only — the old Broadcast title row
    # (icon/subtitle/targets badge) is gone, only the tab switch remains.
    assert html.index('id="bcHubTabsSlot"') > html.index('bc-modal-head')
    assert 'id="bcHeaderCount"' not in html
    assert 'Message, media and recipients — review, then send' not in html
    assert 'page.innerHTML=bcHubTabsHtml()' not in html
    assert "view.innerHTML=bcHubTabsHtml()+view.innerHTML" not in html
    # Inline buttons: plus button below the textarea, row editor + preview
    assert html.index('id="bcText"') < html.index('id="bcButtons"') \
        < html.index('id="bcTemplateName"')
    # New schedule form carries an explicit timezone (default IST)
    assert 'id="schTz"' in html and 'Asia/Kolkata' in html
    for marker in ('data-act="bc-btn-add"', 'bcCleanButtons',
                   'renderBcButtons', 'addBcButton', 'data-btn-label',
                   'data-btn-url', "buttons:bcCleanButtons"):
        assert marker in html, marker
    # Automation is no longer a sidebar nav item (tab inside Broadcast hub)
    assert 'data-nav="automation"' not in html
    assert 'data-nav="broadcast"' in html
    # old #automation deep links land on the hub's Automation tab
    assert "if(key==='automation')state.bcHubTab='automation'" in html


def test_settings_media_storage_ui():
    '''Filebase/S3 storage is configurable from Settings; saved credentials
    are prefilled and the secret is only ever shown masked.'''
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    for marker in ('Media storage (Filebase)', 'id="fbEndpoint"',
                   'id="fbRegion"', 'id="fbBucket"', 'id="fbPrefix"',
                   'id="fbAccessKey"', 'id="fbSecret"',
                   'data-act="storage-save"', 'data-act="storage-test"',
                   "api('/api/storage')",
                   "post('/api/storage',storageForm())",
                   "post('/api/storage/test',storageForm())",
                   'secret_access_key_set',
                   'loadStorageSettings()'):
        assert marker in html, marker


def test_dashboard_sidebar_closes_on_outside_tap():
    '''Mobile sidebar: shared backdrop above content, tap-outside closes.'''
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    for marker in ('function closeSidebar()', 'function syncSidebarBackdrop()',
                   "closest('#backdrop')", "closest('#mobMenu')",
                   'z-index:95', 'overflow-x:hidden;overscroll-behavior:contain',
                   '.brand,.nav-label,.side-foot{flex:none}',
                   '.nav button,.nav .nav-label{flex:none}',
                   'function syncNavFade()', '.scroll-fade{'):
        assert marker in html, marker


def test_dashboard_titles_gone_top_actions_in_sidebar():
    '''Page titles block deleted; sidebar top-actions row deleted;
    the topbar remains only as the mobile menu-button row.'''
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    for gone in ('class="titles"', 'id="pageTitle"', 'id="pageSub"',
                 'function setTitle', 'setTitle(SECTIONS'):
        assert gone not in html, gone
    side_foot = html[html.index('class="side-foot"'):html.index('</aside>')]
    assert 'top-actions' not in side_foot
    assert 'live-pill' not in side_foot
    assert 'data-act="refresh"' not in side_foot
    assert 'me-avatar' not in html
    assert 'id="mobMenu"' in html  # mobile menu button stays in the topbar


def test_dashboard_user_details_are_overlay_from_dots_menu():
    '''Snapshot/Memories/Files live in a slide-over opened from the ⋮
    button in the user chat head — no side column in the layout.'''
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    for marker in ('id="userPanel"', 'id="userScrim"',
                   'data-act="user-panel-open"', 'data-act="user-panel-close"',
                   'id="i-dots"', 'function openUserPanel()',
                   'function closeUserPanel()', '.user-panel{position:absolute',
                   'id="userSide"'):
        assert marker in html, marker
    for gone in ('user-studio', 'class="user-side"'):
        assert gone not in html, gone


async def test_dashboard_chat_tool_toggles_scopes(api, db):
    '''RAG/Web toggles: session and new-user scopes are independent.'''
    created = await (await api.post(
        '/api/chat/sessions', json={'template': 'blank'})).json()
    sid = created['session']['id']
    state = await (await api.get(
        f'/api/chat/tool-toggles?session={sid}')).json()
    assert state['session'] == {'rag': True, 'web': True, 'behaviour': False}
    assert state['new_user'] == {'rag': True, 'web': False}
    assert 'global' not in state
    assert state['effective'] == state['session']

    main_before = await (await api.get(
        '/api/chat/tool-toggles?session=main')).json()
    resp = await api.post('/api/chat/tool-toggles', json={
        'scope': 'session', 'key': 'web', 'enabled': False,
        'session_id': sid})
    data = await resp.json()
    assert data['session']['web'] is False
    assert data['effective']['web'] is False
    main_state = await (await api.get(
        '/api/chat/tool-toggles?session=main')).json()
    # Toggling one session never leaks into another (main keeps its value,
    # seeded from the admin user's legacy tool disables).
    assert main_state['session'] == main_before['session']

    # Bot Behaviour toggle is per-session only (never new_user/global)
    resp = await api.post('/api/chat/tool-toggles', json={
        'scope': 'session', 'key': 'behaviour', 'enabled': True,
        'session_id': sid})
    data = await resp.json()
    assert data['session']['behaviour'] is True
    main_state = await (await api.get(
        '/api/chat/tool-toggles?session=main')).json()
    assert main_state['session']['behaviour'] is False
    resp = await api.post('/api/chat/tool-toggles', json={
        'scope': 'new_user', 'key': 'behaviour', 'enabled': True})
    assert resp.status == 400

    resp = await api.post('/api/chat/tool-toggles', json={
        'scope': 'new_user', 'key': 'rag', 'enabled': False})
    data = await resp.json()
    assert data['new_user']['rag'] is False
    disabled = await db.new_user_disabled_tools()
    assert {'semantic_search', 'read_file', 'web_search'} <= disabled
    assert (await api.get('/api/chat/tool-toggles?session=nope')).status == 404


async def test_rag_grounded_turn_injects_sources_and_blocks_web(db):
    '''RAG ON: backend pre-retrieves (multi-query for promo asks), injects a
    trusted source block, and web_search is not offered that turn.'''
    from sirchatalot.files.rag import Hit
    from tests.test_chat_manager import text_result

    queries = []

    class FakeRAG:
        async def semantic_search(self, text, user_id=None, n_results=None,
                                  max_distance=None):
            queries.append(text)
            return [Hit(document='Fitness plan costs 999 rupees per month '
                                  'with trainer support.',
                        filename='offer.pdf', distance=0.1)]

    manager, registry = make_manager(
        db, [text_result('template based on sources')], files_rag=FakeRAG())
    manager.web_search = object()  # web tool would be offered if not blocked
    outcome = await manager.process_text(
        4242, 'Give me a promotional template using rag',
        rag_grounded=True, disabled_tools={'web_search'})
    assert outcome.text == 'template based on sources'
    call = registry.engines['primary'].calls[0]
    system = call['messages'][0]['content']
    assert 'Trusted source material' in system
    assert 'Fitness plan costs 999 rupees' in system
    assert 'offer.pdf' in system
    assert 'never mention this block' in system
    assert any('offers pricing' in q for q in queries)
    assert 'web_search' not in str(call['tools'])


async def test_rag_grounded_no_hits_stays_natural(db):
    '''RAG ON + no hits: strict no-fabrication block, no internal terms.'''
    from tests.test_chat_manager import text_result

    class EmptyRAG:
        async def semantic_search(self, text, user_id=None, n_results=None,
                                  max_distance=None):
            return []

    manager, registry = make_manager(
        db, [text_result('yeh mujhe nahi pata')], files_rag=EmptyRAG())
    outcome = await manager.process_text(
        4242, 'What is the secret discount code?', rag_grounded=True,
        disabled_tools={'web_search'})
    assert outcome.text == 'yeh mujhe nahi pata'
    system = registry.engines['primary'].calls[0]['messages'][0]['content']
    assert 'No relevant information was found' in system
    assert 'Never mention searches' in system


async def test_rag_off_turn_has_no_grounding_or_retrieval(db):
    '''RAG OFF (default): no pre-retrieval and no grounding block.'''
    from tests.test_chat_manager import text_result

    queries = []

    class SpyRAG:
        async def semantic_search(self, text, user_id=None, n_results=None,
                                  max_distance=None):
            queries.append(text)
            return []

    manager, registry = make_manager(
        db, [text_result('hello')], files_rag=SpyRAG())
    outcome = await manager.process_text(4242, 'hello')
    assert outcome.text == 'hello'
    assert queries == []
    system = registry.engines['primary'].calls[0]['messages'][0]['content']
    assert 'Trusted source material' not in system
    assert 'Grounded source rules' not in system


async def test_behaviour_toggle_controls_persona_and_keyword(db):
    '''behaviour_enabled=False: no master prompt, no keyword replies.
    True: Bot Behaviour applies. None: per-user flag resolves.'''
    from tests.test_chat_manager import text_result

    class StubPersona:
        async def prompt_block(self, **kwargs):
            return '# Persona\\nMASTER SECRET PROMPT'

        async def keyword_reply(self, text):
            return 'KEYWORD REPLY' if text == 'ping' else None

        async def apply_quality(self, text):
            return text

    manager, registry = make_manager(
        db, [text_result('model one'), text_result('model two'),
             text_result('model three')],
        persona=StubPersona())
    engine = registry.engines['primary']

    on = await manager.process_text(4242, 'hello', behaviour_enabled=True)
    assert on.text == 'model one'
    assert 'MASTER SECRET PROMPT' in engine.calls[0]['messages'][0]['content']

    off = await manager.process_text(4242, 'ping', behaviour_enabled=False)
    assert off.text == 'model two'  # keyword fast-path skipped
    assert 'MASTER SECRET PROMPT' not in \
        engine.calls[1]['messages'][0]['content']

    kw = await manager.process_text(4242, 'ping', behaviour_enabled=True)
    assert kw.text == 'KEYWORD REPLY'
    assert len(engine.calls) == 2  # keyword path made no model call

    await db.collection('users').update_one(
        {'_id': 4243}, {'$set': {'behaviour_enabled': False}}, upsert=True)
    resolved = await manager.process_text(4243, 'hello')
    assert resolved.text == 'model three'
    assert 'MASTER SECRET PROMPT' not in \
        engine.calls[2]['messages'][0]['content']


async def test_chat_process_text_honours_disabled_tools(db):
    '''process_text accepts a per-turn disabled_tools override.'''
    from tests.test_chat_manager import text_result

    manager, _ = make_manager(db, [text_result('hello')])
    outcome = await manager.process_text(
        4242, 'hi',
        disabled_tools={'web_search', 'semantic_search', 'read_file'})
    assert outcome is not None and outcome.text == 'hello'


def test_dashboard_chat_tool_toggles_ui_present():
    '''Grouped RAG/Web toggles popover; chat head buttons replaced.'''
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    for marker in ('id="toolsPop"', 'data-act="tools-toggle"',
                   'id="ttSessionRag"', 'id="ttSessionWeb"',
                   'id="ttNewRag"', 'id="ttNewWeb"',
                   'id="ttSessionBehaviour"', 'id="uttUserBehaviour"',
                   'loadToolToggles', 'saveToolToggle',
                   'id="userToolsPop"', 'data-act="user-tools-toggle"',
                   'id="uttUserRag"', 'id="uttUserWeb"',
                   'id="uttNewRag"', 'id="uttNewWeb"',
                   'loadUserToolToggles', 'saveUserToolToggle',
                   'id="botLivePill"', 'id="modelLivePill"',
                   'id="sysLivePill"', 'id="modelRowLiveDot"',
                   'data-act="model-test"', 'loadSettingsLive',
                   'testModelConnection', '/api/models/test',
                   '/api/chat/tool-toggles',
                   'title="Clear chat history"'):
        assert marker in html, marker
    for gone in ('id="broadcastBtn"', 'title="Undo last exchange"',
                 'title="Regenerate last answer"', 'title="Clear this chat"',
                 'ttGlobalRag', 'ttGlobalWeb'):
        assert gone not in html, gone


async def test_dashboard_user_tool_toggles(api, db):
    '''Audience user chat toggles write that user's disabled_tools.'''
    state = await (await api.get('/api/users/424242/tool-toggles')).json()
    assert state['user'] == {'rag': True, 'web': False, 'behaviour': True}
    assert state['new_user'] == {'rag': True, 'web': False}

    data = await (await api.post('/api/users/424242/tool-toggles', json={
        'key': 'web', 'enabled': True})).json()
    assert data['user']['web'] is True
    assert 'web_search' not in await db.get_disabled_tools(424242)

    data = await (await api.post('/api/users/424242/tool-toggles', json={
        'key': 'rag', 'enabled': False})).json()
    assert data['user']['rag'] is False
    assert {'semantic_search', 'read_file'} <= \
        await db.get_disabled_tools(424242)

    data = await (await api.post('/api/users/424242/tool-toggles', json={
        'key': 'behaviour', 'enabled': False})).json()
    assert data['user']['behaviour'] is False
    profile = await db.collection('users').find_one({'_id': 424242})
    assert profile['behaviour_enabled'] is False
    assert (await api.get('/api/users/0/tool-toggles')).status == 400


async def test_dashboard_images_status_requires_auth_probe(db):
    '''Status "connected" needs a successful authenticated probe — a public
    OpenAPI document alone (401 on real endpoints) must not report live.'''
    cfg = make_config(telegram={'token': 't', 'admin_id': 999})
    server = DashboardServer(db, cfg, FakeApplication())
    disc = {'generate': '/api/v1/queue/{queue_id}/enqueue_batch',
            'queue_item': '/api/v1/queue/{queue_id}/i/{item_id}',
            'queue_summary': None,
            'image': '/api/v1/images/i/{image_name}',
            'workflows': '/api/v1/workflows/',
            'workflow_detail': '/api/v1/workflows/i/{workflow_id}',
            'auth_schemes': {'HTTPBearer': {'type': 'http',
                                            'scheme': 'bearer'}},
            'auth_required': True}

    async def fake_discover(base):
        return disc

    async def unauth_call(base, disc_, method, path, json_body=None,
                          timeout=30):
        return 401, {'detail': 'Unauthorized'}

    server._invokeai_discover = fake_discover
    server._invokeai_call = unauth_call
    async with TestClient(TestServer(server._app())) as http:
        bad = await (await http.get('/api/images/status')).json()
        assert bad['reachable'] is True
        assert bad['connected'] is False
        assert bad['authenticated'] is False and bad['auth_failed'] is True
        assert 'token was rejected' in bad['error']

        async def ok_call(base, disc_, method, path, json_body=None,
                          timeout=30):
            if path == '/api/v1/workflows/':
                return 200, []
            return 404, {'detail': 'not found'}

        server._invokeai_call = ok_call
        good = await (await http.get('/api/images/status?force=1')).json()
        assert good['connected'] is True and good['authenticated'] is True


async def test_apply_configured_model_fills_loader_from_server_models(db):
    '''Model injection: configured key wins; identifier filtered to schema
    fields; family-matched auto-pick when nothing is configured.'''
    cfg = make_config(telegram={'token': 't', 'admin_id': 999})
    server = DashboardServer(db, cfg, FakeApplication())
    models = [
        {'key': 'k1', 'hash': 'h1', 'name': 'Bad VAE', 'type': 'vae',
         'base': 'flux', 'junk': 1},
        {'key': 'k2', 'hash': 'h2', 'name': 'My SDXL', 'type': 'main',
         'base': 'sdxl', 'format': 'checkpoint', 'junk': 2},
        {'key': 'k3', 'hash': 'h3', 'name': 'Other', 'type': 'main',
         'base': 'flux'}]

    async def fake_call(base, disc_, method, path, json_body=None,
                        timeout=30):
        return 200, {'models': models}

    server._invokeai_call = fake_call
    disc = {'models': '/api/v2/models/',
            'model_id_fields': ['key', 'hash', 'name', 'type', 'base',
                                'format']}
    graph = {'id': 'g', 'edges': [], 'nodes': {
        'l1': {'id': 'l1', 'type': 'sdxl_model_loader'}}}
    out = await server._apply_configured_model('http://x', disc, graph)
    assert out['nodes']['l1']['model']['key'] == 'k2'
    assert 'junk' not in out['nodes']['l1']['model']

    await db.set_meta('invokeai_image_model', 'k3')
    graph2 = {'id': 'g', 'edges': [], 'nodes': {
        'l1': {'id': 'l1', 'type': 'sdxl_model_loader'}}}
    out2 = await server._apply_configured_model('http://x', disc, graph2)
    assert out2['nodes']['l1']['model']['key'] == 'k3'


def test_build_zimage_graph_from_installed_models():
    '''Z-Image builder wires loader/encoders/denoise from installed models.'''
    models = [
        {'key': 'vlk', 'hash': 'vlh', 'name': 'Qwen3-VL 4B Encoder',
         'type': 'qwen3_vl_encoder', 'base': 'any', 'junk': 0},
        {'key': 'vk', 'hash': 'vh', 'name': 'VAE', 'type': 'vae',
         'base': 'flux', 'junk': 1},
        {'key': 'ek', 'hash': 'eh', 'name': 'Qwen Encoder',
         'type': 'qwen3_encoder', 'base': 'any', 'junk': 2},
        {'key': 'zk', 'hash': 'zh', 'name': 'Z-Image Turbo', 'type': 'main',
         'base': 'z-image', 'format': 'gguf_quantized', 'junk': 3}]
    g = DashboardServer._build_zimage_graph(
        models, 'a red cube', 'blurry',
        ['key', 'hash', 'name', 'type', 'base', 'format'], '')
    assert g['nodes']['loader']['type'] == 'z_image_model_loader'
    assert g['nodes']['loader']['model']['key'] == 'zk'
    assert 'junk' not in g['nodes']['loader']['model']
    assert g['nodes']['loader']['qwen3_encoder_model']['key'] == 'ek'
    assert g['nodes']['loader']['vae_model']['key'] == 'vk'
    assert g['nodes']['enc_pos']['prompt'] == 'a red cube'
    assert g['nodes']['enc_neg']['prompt'] == 'blurry'
    assert g['nodes']['l2i']['type'] == 'z_image_l2i'
    assert g['nodes']['denoise']['width'] == 1024
    assert g['nodes']['denoise']['height'] == 1024
    g2 = DashboardServer._build_zimage_graph(
        models, 'a red cube', 'blurry',
        ['key', 'hash', 'name', 'type', 'base', 'format'], '', 768, 1152)
    assert g2['nodes']['denoise']['width'] == 768
    assert g2['nodes']['denoise']['height'] == 1152
    assert DashboardServer._build_zimage_graph(
        [{'key': 'x', 'type': 'vae', 'base': 'flux'}], 'p', '') is None
    # Schema requires multiples of 16 (e.g. a 1080 request must be rounded).
    g3 = DashboardServer._build_zimage_graph(
        models, 'a red cube', 'blurry',
        ['key', 'hash', 'name', 'type', 'base', 'format'], '', 1080, 1000)
    assert g3['nodes']['denoise']['width'] % 16 == 0
    assert g3['nodes']['denoise']['height'] % 16 == 0
    assert DashboardServer._graph_output_size(g3, 1080, 1000) == (
        g3['nodes']['denoise']['width'], g3['nodes']['denoise']['height'])


def test_image_size_parsing_and_clamp():
    '''Size input: explicit dims win, "WxH" string works, clamped to
    256–2048 and rounded to multiples of 8; junk falls back to 1024.'''
    assert DashboardServer._image_size({}) == (1024, 1024)
    assert DashboardServer._image_size(
        {'width': 768, 'height': 1152}) == (768, 1152)
    assert DashboardServer._image_size(
        {'size': '720x1280'}) == (720, 1280)
    assert DashboardServer._image_size(
        {'width': 99999, 'height': 10}) == (2048, 256)
    assert DashboardServer._image_size(
        {'width': 1000, 'height': 'junk'}) == (1000, 1024)


def test_build_flux3_graph_from_installed_models():
    '''FLUX.3 builder wires flux3 loader + VL encoder + flux2-base VAE and
    rounds dimensions to multiples of 16 (schema requirement).'''
    models = [
        {'key': 'vk1', 'name': 'FLUX.1 ae', 'type': 'vae', 'base': 'flux'},
        {'key': 'vk2', 'name': 'FLUX.2 VAE', 'type': 'vae', 'base': 'flux2'},
        {'key': 'ek', 'name': 'Qwen3-VL 4B Encoder',
         'type': 'qwen3_vl_encoder', 'base': 'any'},
        {'key': 'fk', 'name': 'FLUX.3 Klein (GGUF Q4_K_M)', 'type': 'main',
         'base': 'flux3', 'format': 'gguf_quantized'}]
    g = DashboardServer._build_flux3_graph(
        models, 'a red cube', 'blurry',
        ['key', 'hash', 'name', 'type', 'base', 'format'], '', 1000, 768)
    assert g['nodes']['loader']['type'] == 'flux3_model_loader'
    assert g['nodes']['loader']['model']['key'] == 'fk'
    assert g['nodes']['loader']['qwen3_vl_encoder_model']['key'] == 'ek'
    assert g['nodes']['loader']['vae_model']['key'] == 'vk2'
    assert g['nodes']['denoise']['type'] == 'flux3_denoise'
    assert g['nodes']['denoise']['width'] % 16 == 0
    assert g['nodes']['denoise']['height'] == 768
    assert g['nodes']['vdecode']['type'] == 'flux2_vae_decode'
    assert DashboardServer._build_flux3_graph(
        [{'key': 'x', 'type': 'main', 'base': 'sdxl'}], 'p', '') is None
    assert DashboardServer._workflow_prefer_for_base('flux3') == \
        ('text to image - flux',)


def test_invokeai_discovery_and_payload_helpers():
    '''OpenAPI discovery finds enqueue/queue/image/workflow paths dynamically;
    graph adaptation sets prompt/negative/seed; job state normalization.'''
    spec = {'paths': {
        '/api/v1/queue/{queue_id}/enqueue_batch': {'post': {}},
        '/api/v1/queue/{queue_id}/i/{item_id}': {'get': {}},
        '/api/v1/images/i/{image_name}': {'get': {}},
        '/api/v1/images/i/{image_name}/full': {'get': {}},
        '/api/v1/workflows/': {'get': {}},
        '/api/v1/workflows/i/{workflow_id}': {'get': {}},
        '/api/v1/models/': {'get': {}},
    }, 'components': {'securitySchemes': {
        'HTTPBearer': {'type': 'http', 'scheme': 'bearer'}}},
        'security': [{'HTTPBearer': []}]}
    disc = DashboardServer._parse_invokeai_spec(spec)
    assert disc['generate'].endswith('/enqueue_batch')
    assert disc['queue_item'].endswith('/i/{item_id}')
    assert disc['image'].endswith('/images/i/{image_name}/full')
    assert disc['workflows'].endswith('/workflows/')
    assert disc['auth_required'] is True

    graph = {'id': 'g', 'nodes': {
        'a': {'id': 'a', 'type': 'txt2img', 'fields': {
            'prompt': 'old', 'negative_prompt': 'bad', 'seed': 5}},
        'b': {'id': 'b', 'type': 'compel_neg',
              'fields': {'prompt': 'oldneg'}}}, 'edges': []}
    adapted = DashboardServer._adapt_invoke_graph(
        graph, 'new prompt', 'no blur')
    assert adapted['nodes']['a']['fields']['prompt'] == 'new prompt'
    assert adapted['nodes']['a']['fields']['negative_prompt'] == 'no blur'
    assert adapted['nodes']['a']['fields']['seed'] != 5
    assert adapted['nodes']['b']['fields']['prompt'] == 'no blur'
    assert graph['nodes']['a']['fields']['prompt'] == 'old'

    # Frontend workflow format (nodes list of invocation wrappers with
    # data.inputs descriptors) converts to API dict format.
    frontend = {'id': 'wf', 'nodes': [
        {'id': 'n1', 'type': 'invocation', 'position': {'x': 0, 'y': 0},
         'data': {'id': 'n1', 'version': '1.3.0', 'nodePack': 'invokeai',
                  'label': '', 'type': 'compel',
                  'inputs': {'prompt': {'name': 'prompt', 'value': 'old'},
                             'clip': {'name': 'clip', 'label': ''}}}},
        {'id': 'n2', 'type': 'invocation',
         'data': {'id': 'n2', 'type': 'noise',
                  'inputs': {'seed': {'value': 7},
                             'width': {'value': 512}}}}],
        'edges': [{'id': 'e1', 'source': 'n2', 'target': 'n1',
                   'sourceHandle': 'value', 'targetHandle': 'clip'}]}
    converted = DashboardServer._adapt_invoke_graph(frontend, 'new prompt')
    assert converted['nodes']['n1']['type'] == 'compel'
    assert converted['nodes']['n1']['prompt'] == 'new prompt'
    assert 'clip' not in converted['nodes']['n1']
    assert converted['edges'][0]['source'] == {'node_id': 'n2', 'field': 'value'}
    assert converted['edges'][0]['destination'] == {'node_id': 'n1', 'field': 'clip'}
    sized = DashboardServer._adapt_invoke_graph(
        frontend, 'new prompt', '', 768, 1152)
    assert sized['nodes']['n2']['width'] == 768
    assert sized['nodes']['n2']['height'] == 1152

    # String-node prompt wiring + collapsed edges are dropped on convert.
    frontend2 = {'id': 'wf2', 'nodes': [
        {'id': 'p1', 'type': 'invocation',
         'data': {'id': 'p1', 'type': 'string',
                  'inputs': {'value': {'value': 'old positive'}}}},
        {'id': 'c1', 'type': 'invocation',
         'data': {'id': 'c1', 'type': 'compel',
                  'inputs': {'prompt': {'name': 'prompt'},
                             'clip': {'name': 'clip'}}}},
        {'id': 'd1', 'type': 'invocation',
         'data': {'id': 'd1', 'type': 'denoise_latents',
                  'inputs': {'positive_conditioning': {'name': 'positive_conditioning'}}}}],
        'edges': [
            {'id': 'e1', 'type': 'default', 'source': 'p1', 'target': 'c1',
             'sourceHandle': 'value', 'targetHandle': 'prompt'},
            {'id': 'e2', 'type': 'default', 'source': 'c1', 'target': 'd1',
             'sourceHandle': 'conditioning',
             'targetHandle': 'positive_conditioning'},
            {'id': 'e3', 'type': 'collapsed', 'source': 'p1',
             'target': 'c1'}]}
    conv2 = DashboardServer._adapt_invoke_graph(
        frontend2, 'new prompt', 'neg text')
    assert conv2['nodes']['p1']['value'] == 'new prompt'
    assert len(conv2['edges']) == 2

    done = DashboardServer._extract_job_state(
        {'queue_item': {'status': 'completed'},
         'results': {'images': [{'image_name': 'x.webp'}]}})
    assert done['status'] == 'completed' and done['images'] == ['x.webp']
    running = DashboardServer._extract_job_state(
        {'queue_item': {'status': 'in_progress', 'progress': 0.5}})
    assert running['status'] == 'running' and running['progress'] == 0.5


async def test_dashboard_images_generate_gallery_and_stage(db):
    '''Generate via workflows template -> poll -> persist -> stage for broadcast.'''
    cfg = make_config(telegram={'token': 't', 'admin_id': 999})
    server = DashboardServer(db, cfg, FakeApplication())
    disc = {'generate': '/api/v1/queue/{queue_id}/enqueue_batch',
            'queue_item': '/api/v1/queue/{queue_id}/i/{item_id}',
            'queue_summary': None,
            'image': '/api/v1/images/i/{image_name}',
            'workflows': '/api/v1/workflows/',
            'workflow_detail': '/api/v1/workflows/i/{workflow_id}',
            'auth_schemes': {}, 'auth_required': False}
    sent = {}

    async def fake_discover(base):
        return disc

    async def fake_call(base, disc_, method, path, json_body=None,
                        timeout=30):
        if path == '/api/v1/workflows/':
            return 200, [{'id': 'wf1', 'name': 'Text to Image'}]
        if path == '/api/v1/workflows/i/wf1':
            return 200, {'workflow': {'id': 'wf1'}, 'graph': {
                'id': 'g', 'nodes': {'n1': {
                    'id': 'n1', 'type': 'txt2img',
                    'fields': {'prompt': 'old', 'seed': 1}}}, 'edges': []}}
        if path.endswith('/enqueue_batch'):
            sent['body'] = json_body
            return 200, {'queue_id': 'default', 'item_ids': [7],
                         'enqueued': 1}
        if path == '/api/v1/queue/default/i/7':
            return 200, {'queue_item': {'status': 'completed'},
                         'results': {'images': [{'image_name': 'img1.webp'}]}}
        return 404, {'detail': 'not found'}

    async def fake_fetch(base, disc_, image_name):
        return b'PNGDATA', 'image/webp'

    server._invokeai_discover = fake_discover
    server._invokeai_call = fake_call
    server._invokeai_fetch_bytes = fake_fetch

    async with TestClient(TestServer(server._app())) as http:
        gen = await (await http.post('/api/images/generate', json={
            'prompt': 'a red cube', 'negative_prompt': 'blurry',
            'width': 768, 'height': 1152})).json()
        assert gen['job_id'] == 'default:7'
        assert gen['width'] == 768 and gen['height'] == 1152
        fields = sent['body']['batch']['graph']['nodes']['n1']['fields']
        assert fields['prompt'] == 'a red cube'
        assert fields['width'] == 768 and fields['height'] == 1152

        job = await (await http.get(
            '/api/images/jobs/default%3A7')).json()
        assert job['status'] == 'completed'
        assert job['images'][0]['image_name'] == 'img1.webp'
        rid = job['images'][0]['id']

        gallery = await (await http.get('/api/images/gallery')).json()
        assert [g['prompt'] for g in gallery['images']] == ['a red cube']
        assert gallery['images'][0]['width'] == 768
        assert gallery['images'][0]['height'] == 1152

        staged = await (await http.post(
            f'/api/images/{rid}/stage', json={})).json()
        assert staged['kind'] == 'photo'
        assert server._broadcast_media[staged['media_token']]['data'] == \
            b'PNGDATA'


async def test_dashboard_images_delete_removes_gallery_record(api, db):
    '''DELETE /api/images/{rid} removes the gallery record (404 if absent).'''
    from datetime import datetime, timezone
    coll = db.collection('generated_images')
    await coll.insert_one({
        '_id': 'deltest1', 'job_id': 'j1', 'image_name': 'x.webp',
        'prompt': 'to delete', 'negative_prompt': '', 'width': 512,
        'height': 512, 'base_url': '',
        'created_at': datetime.now(timezone.utc)})
    before = await (await api.get('/api/images/gallery')).json()
    assert [g['id'] for g in before['images']] == ['deltest1']

    resp = await api.delete('/api/images/deltest1')
    body = await resp.json()
    assert resp.status == 200 and body['deleted'] is True and body['id'] == 'deltest1'

    after = await (await api.get('/api/images/gallery')).json()
    assert after['images'] == []
    again = await api.delete('/api/images/deltest1')
    assert again.status == 404


async def test_dashboard_images_settings_never_returns_token(api, db):
    resp = await api.post('/api/images/settings', json={
        'server_url': 'http://127.0.0.1:9999/', 'auth_token': 'sekret123',
        'image_model': 'model-key-1'})
    body = await resp.json()
    assert body['server_url'] == 'http://127.0.0.1:9999'
    assert body['auth_configured'] is True
    assert body['image_model'] == 'model-key-1'
    assert await db.get_meta('invokeai_image_model') == 'model-key-1'
    assert 'sekret123' not in str(body)

    # Partial saves (e.g. changing only the image model, or a blank token
    # field) must never clear the server URL or the saved token — that
    # made the model selection appear to reset after a refresh.
    resp = await api.post('/api/images/settings', json={
        'image_model': 'model-key-2', 'auth_token': ''})
    body = await resp.json()
    assert body['server_url'] == 'http://127.0.0.1:9999'
    assert body['image_model'] == 'model-key-2'
    assert body['auth_configured'] is True
    assert await db.get_meta('invokeai_auth_token') == 'sekret123'
    assert await db.get_meta('invokeai_server_url') == 'http://127.0.0.1:9999'
    status = await (await api.get('/api/images/status')).json()
    assert status['image_model'] == 'model-key-2'
    assert status['server_url'] == 'http://127.0.0.1:9999'

    # An OpenAI-style base ending in /v1 is normalized to the InvokeAI
    # server root; otherwise discovery fetches /v1/openapi.json and gets
    # the web UI's HTML catch-all (false "not reachable").
    resp = await api.post('/api/images/settings', json={
        'server_url': 'http://127.0.0.1:9999/v1/'})
    body = await resp.json()
    assert body['server_url'] == 'http://127.0.0.1:9999'
    assert await db.get_meta('invokeai_server_url') == 'http://127.0.0.1:9999'


def test_dashboard_images_ui_present():
    '''Images section: prompt/generate, status pill, skeletons, gallery.'''
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    for marker in ('data-nav="images"', 'render:renderImages',
                   'id="imgCanvas"', 'id="imgPrompt"', 'id="imgStatusPill"',
                   'data-act="images-generate"',
                   'data-act="images-gallery-open"',
                   'id="imgGalleryOverlay"', 'data-act="image-use"',
                   'data-act="image-delete"', 'deleteGeneratedImage',
                   "del('/api/images/'+encodeURIComponent(rid))",
                   'id="invServerUrl"', 'id="invAuthToken"',
                   'id="invLivePill"', 'data-act="invokeai-test"',
                   'id="invImageModel"', 'loadInvokeaiModels',
                   'testInvokeaiConnection', 'syncInvLive',
                   'data-act="invokeai-settings-save"',
                   'id="imgSize"', 'id="imgCustomSize"', 'id="imgWidth"',
                   'id="imgHeight"', 'imgSizeSelection',
                   'restoreImgSizeControls',
                   'pollImageJob', '/api/images/generate', 'img-skel',
                   'id="invTestResult"', 'renderInvTestResult'):
        assert marker in html, marker
    # InvokeAI connection settings live in Settings, not on the Images card
    assert 'class="img-settings"' not in html
    assert 'id="imgServerUrl"' not in html
    assert 'id="imgAuthToken"' not in html


def _campaign_fake_llm(counters=None, fail_text_once=False):
    counters = counters if counters is not None else {}

    async def fake_chat(system, user, max_tokens=1200):
        counters.setdefault('systems', []).append(system)
        counters.setdefault('users', []).append(user)
        if 'senior advertising strategist' in system:
            counters['understand'] = counters.get('understand', 0) + 1
            return json.dumps({'objective': 'Sell gym memberships',
                               'audience': 'Beginners',
                               'product': 'Morning yoga batch',
                               'angle': 'First week free',
                               'key_message': 'Calm mornings, friendly coach'})
        if 'separate verified company facts' in system:
            counters['research'] = counters.get('research', 0) + 1
            return json.dumps({'verified_facts': ['Opens at 6 AM daily'],
                               'external_facts': [], 'notes': 'From docs'})
        if 'advertising copywriter' in system:
            counters['text'] = counters.get('text', 0) + 1
            if fail_text_once and counters['text'] == 1:
                raise RuntimeError('model exploded')
            return json.dumps({'headline': 'Your Calmest Morning Yet',
                               'copy': 'Join our morning yoga batch today.',
                               'benefits': ['First week free', 'Small groups'],
                               'cta': 'Book your free trial today'})
        if 'visual creative director' in system:
            counters['visual'] = counters.get('visual', 0) + 1
            return json.dumps({
                'image_prompt': 'Bright yoga studio at sunrise, people stretching, warm light',
                'negative_prompt': 'blurry, watermark',
                'aspect_ratio': '768x1024', 'style_notes': 'photorealistic'})
        raise AssertionError(f'unexpected LLM system prompt: {system[:80]}')

    return fake_chat


async def _campaign_stub_server(db, *, fail_text_once=False):
    cfg = make_config(telegram={'token': 't', 'admin_id': 999})
    server = DashboardServer(db, cfg, FakeApplication())
    counters = {}
    server._campaign_chat_text = _campaign_fake_llm(counters, fail_text_once)

    async def fake_rag(queries):
        return [{'text': 'The studio opens at 6 AM daily.',
                 'filename': 'info.txt'}]

    async def fake_web_fail(query):
        raise AssertionError('web search must not run when RAG has facts')

    async def fake_image(prompt, negative, width, height, persist_key):
        assert (width, height) == (1024, 1024)
        views = await server._persist_generated(
            'http://invokeai.local', persist_key, prompt, negative,
            ['camp-img.png'], width, height)
        return views[0]

    async def fake_discover(base):
        return {'image': '/api/v1/images/i/{image_name}/full'}

    async def fake_fetch(base, disc_, image_name):
        return b'\x89PNG\r\n\x1a\nfake-bytes', 'image/png'

    server._campaign_rag_facts = fake_rag
    server._campaign_web_facts = fake_web_fail
    server._campaign_generate_image = fake_image
    server._invokeai_discover = fake_discover
    server._invokeai_fetch_bytes = fake_fetch
    return server, counters


async def _campaign_poll(http, cid, want=('ready', 'approved', 'failed')):
    for _ in range(300):
        data = await (await http.get(
            f'/api/campaigns/{cid}')).json()
        if data['campaign']['status'] in want:
            return data['campaign']
        await asyncio.sleep(0.02)
    raise AssertionError('campaign did not reach a terminal status')


async def test_campaign_pipeline_end_to_end_and_approval(db):
    '''One prompt -> all six phases -> editable preview -> approve ->
    snapshot preserved through later edits -> duplicate/upload/delete.'''
    server, counters = await _campaign_stub_server(db)
    async with TestClient(TestServer(server._app())) as http:
        created = await http.post('/api/campaigns', json={
            'prompt': 'Promote our morning yoga batch',
            'links': 'Join group | https://t.me/yogabatch\n'
                     'Website | yoga.example.com'})
        body = await created.json()
        assert created.status == 200
        cid = body['campaign']['id']

        camp = await _campaign_poll(http, cid)
        assert camp['status'] == 'ready'
        assert all(camp['phases'][p]['status'] == 'completed'
                   for p in DashboardServer.CAMPAIGN_PHASES)
        assert camp['phases']['understand']['output']['product'] == \
            'Morning yoga batch'
        assert camp['phases']['research']['output']['verified_facts'] == \
            ['Opens at 6 AM daily']
        final = camp['final']
        assert final['headline'] == 'Your Calmest Morning Yet ✨'
        assert final['cta'] == 'Book your free trial today ✨'
        assert final['copy'].startswith('✨ ')
        assert final['width'] == 1024 and final['height'] == 1024
        # Campaign images are always square even if the model suggests
        # another aspect ratio (fake visual returns 768x1024 above).
        assert camp['phases']['visual']['output']['aspect_ratio'] == \
            '1024x1024'
        assert final['links'] == [
            {'label': 'Join group', 'url': 'https://t.me/yogabatch'},
            {'label': 'Website', 'url': 'https://yoga.example.com'}]
        assert 'hashtags' not in final
        assert any('https://t.me/yogabatch' in u for u in counters['users'])
        assert camp['image_url'].startswith('/api/images/file/')
        image_id = final['image_id']

        # Edit text + links only — image must not change.
        edited = await (await http.post(f'/api/campaigns/{cid}', json={
            'headline': 'Edited Headline',
            'links': 'New link | https://t.me/newinner'})).json()
        assert edited['campaign']['final']['headline'] == 'Edited Headline'
        assert edited['campaign']['final']['links'] == [
            {'label': 'New link', 'url': 'https://t.me/newinner'}]
        assert edited['campaign']['final']['image_id'] == image_id

        # Regenerate image only — text must not change.
        regen = await (await http.post(
            f'/api/campaigns/{cid}/image/regenerate', json={
                'image_prompt': 'A totally new visual concept'})).json()
        assert regen['campaign']['status'] == 'generating'
        camp = await _campaign_poll(http, cid)
        assert camp['final']['headline'] == 'Edited Headline'
        assert camp['final']['image_prompt'] == 'A totally new visual concept'
        assert counters['text'] == 1  # text phase never re-ran

        # Approve, then edit — snapshot must preserve the approved version.
        approved = await (await http.post(
            f'/api/campaigns/{cid}/approve', json={})).json()
        assert approved['campaign']['status'] == 'approved'
        assert approved['campaign']['approved_snapshot']['headline'] == \
            'Edited Headline'
        draft = await (await http.post(f'/api/campaigns/{cid}', json={
            'headline': 'Later Draft Change'})).json()
        assert draft['campaign']['status'] == 'ready'
        assert draft['campaign']['approved_snapshot']['headline'] == \
            'Edited Headline'

        # "Use in broadcast": staging the generated campaign image.
        staged_gen = await (await http.post(
            f'/api/campaigns/{cid}/image/stage', json={})).json()
        assert staged_gen['kind'] == 'photo'
        assert server._broadcast_media[
            staged_gen['media_token']]['data'].startswith(b'\x89PNG')

        # Upload a replacement image.
        tiny_png = ('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8'
                    'Xw8AAwMCAO+ip1sAAAAASUVORK5CYII=')
        up = await (await http.post(f'/api/campaigns/{cid}/image/upload',
                                    json={'filename': 'mine.png',
                                          'content_type': 'image/png',
                                          'data': tiny_png})).json()
        assert up['campaign']['image_url'].endswith('/image-bytes')
        img_resp = await http.get(up['campaign']['image_url'])
        assert img_resp.status == 200
        assert img_resp.content_type == 'image/png'
        staged_up = await (await http.post(
            f'/api/campaigns/{cid}/image/stage', json={})).json()
        assert staged_up['kind'] == 'photo'
        assert server._broadcast_media[
            staged_up['media_token']]['data'].startswith(b'\x89PNG')

        # Duplicate drops approval; delete removes it.
        dup = await (await http.post(
            f'/api/campaigns/{cid}/duplicate', json={})).json()
        dup_id = dup['campaign']['id']
        assert dup_id != cid
        assert dup['campaign']['approved_snapshot'] is None
        gone = await http.delete(f'/api/campaigns/{dup_id}')
        assert gone.status == 200

        listing = await (await http.get('/api/campaigns')).json()
        assert any(c['id'] == cid for c in listing['campaigns'])


async def test_company_logo_save_and_reuse_in_campaigns(db):
    server, counters = await _campaign_stub_server(db)
    tiny_png = ('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8'
                'Xw8AAwMCAO+ip1sAAAAASUVORK5CYII=')
    async with TestClient(TestServer(server._app())) as http:
        info = await (await http.get('/api/company-logo')).json()
        assert info['saved'] is False
        saved = await (await http.post('/api/company-logo', json={
            'filename': 'logo.png', 'content_type': 'image/png',
            'data': tiny_png})).json()
        assert saved['saved'] is True
        assert saved['filename'] == 'logo.png'
        assert saved['logo_url'].startswith('/api/company-logo/bytes')
        img = await http.get(saved['logo_url'])
        assert img.status == 200 and img.content_type == 'image/png'
        assert (await img.read()).startswith(b'\x89PNG')
        info = await (await http.get('/api/company-logo')).json()
        assert info['saved'] is True and info['filename'] == 'logo.png'

        # A campaign created without its own logo upload reuses the saved one.
        created = await (await http.post('/api/campaigns', json={
            'prompt': 'Promote our yoga batch'})).json()
        cid = created['campaign']['id']
        assert created['campaign']['logo_url'].endswith('/logo')
        logo_resp = await http.get(created['campaign']['logo_url'])
        assert logo_resp.status == 200
        camp = await _campaign_poll(http, cid)
        assert camp['status'] == 'ready'
    assert any('company logo' in u for u in counters['users'])


async def test_campaign_failed_phase_retry_keeps_successes(db):
    '''A failed phase marks the campaign failed; retrying it re-runs only
    that phase onward, keeping earlier outputs (LLM call counts prove it).'''
    server, counters = await _campaign_stub_server(db, fail_text_once=True)
    async with TestClient(TestServer(server._app())) as http:
        created = await (await http.post('/api/campaigns', json={
            'prompt': 'Promote the yoga batch'})).json()
        cid = created['campaign']['id']
        camp = await _campaign_poll(http, cid, want=('failed',))
        assert camp['phases']['understand']['status'] == 'completed'
        assert camp['phases']['research']['status'] == 'completed'
        assert camp['phases']['text']['status'] == 'failed'
        assert 'model exploded' in camp['phases']['text']['error']
        assert camp['phases']['image']['status'] == 'pending'

        retried = await (await http.post(
            f'/api/campaigns/{cid}/retry', json={'phase': 'text'})).json()
        assert retried['campaign']['status'] == 'generating'
        camp = await _campaign_poll(http, cid)
        assert camp['status'] == 'ready'
        assert counters['understand'] == 1
        assert counters['research'] == 1
        assert counters['text'] == 2
        assert camp['phases']['understand']['output']['audience'] == \
            'Beginners'


async def test_campaign_uses_configured_persona_company_and_language(db):
    '''Audit: campaign phases must take company details and language from
    the configured persona settings (MongoDB), never hardcoded values —
    no baked-in language, company name or facts in the prompts.'''
    await PersonaStore(db).save_persona({
        'name': 'Acme Bot', 'language': 'Hindi',
        'company': {'name': 'Acme Yoga',
                    'facts': ['First trial class is free']}})
    server, counters = await _campaign_stub_server(db)
    async with TestClient(TestServer(server._app())) as http:
        created = await (await http.post('/api/campaigns', json={
            'prompt': 'Promote our classes'})).json()
        camp = await _campaign_poll(http, created['campaign']['id'])
        assert camp['status'] == 'ready'
    assert any('Acme Yoga' in u for u in counters['users'])
    assert any('First trial class is free' in u for u in counters['users'])
    assert any('in Hindi' in s for s in counters['systems'])
    assert not any('clear English' in s for s in counters['systems'])


async def test_campaign_filters_placeholders_and_grounds_every_phase_with_rag(db):
    '''Placeholder company settings are never sent as facts; RAG excerpts
    reach understand, research, text and visual prompts.'''
    await PersonaStore(db).save_persona({'company': {
        'name': '[BTC Construction]', 'role': 'Agent',
        'notes': 'Coming soon',
        'facts': ['Company description: [Company description]',
                  'Real configured fact']}})
    server, counters = await _campaign_stub_server(db)
    async with TestClient(TestServer(server._app())) as http:
        created = await (await http.post('/api/campaigns', json={
            'prompt': 'Create a good morning post for btc india'})).json()
        camp = await _campaign_poll(http, created['campaign']['id'])
        assert camp['status'] == 'ready'
        research = camp['phases']['research']['output']
        assert research['rag_hits'] == 1
        assert research['rag_excerpts'] == ['The studio opens at 6 AM daily.']
    prompts = counters['users']
    for placeholder in ('[BTC Construction]', 'Coming soon',
                        'Company description', '[Company description]'):
        assert all(placeholder not in u for u in prompts)
    assert any('Real configured fact' in u for u in prompts)
    assert sum('The studio opens at 6 AM daily.' in u for u in prompts) >= 4
    assert any('everyday words' in s for s in counters['systems'])
    assert any('emoji' in s for s in counters['systems'])


async def test_campaign_text_without_facts_warns_model(db):
    server, _counters = await _campaign_stub_server(db)

    async def no_rag(_queries):
        return []

    async def no_web(_query):
        return []

    server._campaign_rag_facts = no_rag
    server._campaign_web_facts = no_web
    captured = []

    async def fake_chat(system, user, max_tokens=1200):
        captured.append((system, user))
        if 'senior advertising strategist' in system:
            return json.dumps({'objective': 'o', 'audience': 'a',
                               'product': 'p', 'angle': 'x',
                               'key_message': 'm'})
        if 'separate verified' in system:
            return json.dumps({'verified_facts': ['[Company description]'],
                               'external_facts': [], 'notes': ''})
        if 'copywriter' in system:
            return json.dumps({'headline': 'H', 'copy': 'C',
                               'benefits': ['B'], 'cta': 'A'})
        return json.dumps({'image_prompt': 'p', 'aspect_ratio': '1024x1024'})

    server._campaign_chat_text = fake_chat
    doc = {'prompt': 'p', 'phases': {}}
    understand = await server._campaign_phase('c1', 'understand', doc)
    doc['phases']['understand'] = {'output': understand}
    research = await server._campaign_phase('c1', 'research', doc)
    assert research['verified_facts'] == []
    doc['phases']['research'] = {'output': research}
    await server._campaign_phase('c1', 'text', doc)
    text_user = [u for s, u in captured if 'copywriter' in s][0]
    assert 'do not invent any company features' in text_user


async def test_apply_overrides_restores_feature_toggles(db):
    from sirchatalot.dashboard import apply_overrides, save_overrides
    cfg = make_config()
    await save_overrides(db, {'features': {'files': True, 'web': True}})
    await apply_overrides(cfg, db)
    assert cfg.files is not None
    assert cfg.files.embeddings.provider == 'local'
    assert cfg.files.max_distance == 1.0
    assert cfg.web is not None
    assert cfg.memory is None
    cfg2 = make_config(files={'embeddings': {'provider': 'local'}})
    await save_overrides(db, {'features': {'files': False}})
    await apply_overrides(cfg2, db)
    assert cfg2.files is None


def test_campaign_strip_urls_keeps_only_operator_links():
    from sirchatalot.dashboard import DashboardServer
    text = 'Join now 🚀 https://example.com/x and visit www.foo.com today.'
    cleaned = DashboardServer._campaign_strip_urls(text)
    assert 'http' not in cleaned and 'www.' not in cleaned
    assert 'Join now 🚀' in cleaned and 'today.' in cleaned


def test_campaign_language_phrase_defaults_to_simple_english():
    from sirchatalot.dashboard import DashboardServer
    vague = 'Hindi, English, or Hinglish or indian regional language'
    assert 'everyday English' in DashboardServer._campaign_language_phrase(vague)
    assert DashboardServer._campaign_language_phrase('') != ''
    assert 'everyday English' in DashboardServer._campaign_language_phrase('')
    assert DashboardServer._campaign_language_phrase('Hindi') == 'Hindi'


def test_campaign_composite_logo_overlays_logo():
    import base64
    from io import BytesIO
    from PIL import Image
    from sirchatalot.dashboard import DashboardServer
    base_buf = BytesIO()
    Image.new('RGB', (200, 150), (20, 120, 200)).save(base_buf, format='PNG')
    logo_buf = BytesIO()
    Image.new('RGBA', (40, 20), (255, 0, 0, 255)).save(logo_buf, format='PNG')
    logo_b64 = base64.b64encode(logo_buf.getvalue()).decode()
    out, ctype = DashboardServer._campaign_composite_logo(
        base_buf.getvalue(), 'image/png', logo_b64)
    assert ctype == 'image/png' and out != base_buf.getvalue()
    im = Image.open(BytesIO(out)).convert('RGB')
    assert im.size == (200, 150)
    # Logo itself is pasted directly at the top-left margin (10,10)...
    assert im.getpixel((12, 12)) == (255, 0, 0)
    # ...with NO white background card behind it (corner keeps base color).
    assert im.getpixel((2, 2)) == (20, 120, 200)


def test_campaign_logo_prepare_removes_white_background_and_trims():
    from io import BytesIO
    from PIL import Image, ImageDraw
    from sirchatalot.dashboard import DashboardServer
    src = Image.new('RGB', (100, 60), (255, 255, 255))
    draw = ImageDraw.Draw(src)
    draw.rounded_rectangle([20, 10, 80, 50], radius=8, fill=(200, 0, 0))
    draw.rectangle([40, 25, 60, 35], fill=(255, 255, 255))
    prepared, changed = DashboardServer._campaign_logo_prepare(src)
    assert changed is True
    # White edge-connected background became transparent and was trimmed.
    assert prepared.size == (61, 41)
    assert prepared.getpixel((0, 0))[3] < 128
    # Badge body and its interior white artwork stay opaque.
    assert prepared.getpixel((5, 5)) == (200, 0, 0, 255)
    assert prepared.getpixel((25, 20))[3] == 255
    # PNG-bytes helper returns cleaned bytes for such logos.
    buf = BytesIO()
    src.save(buf, format='PNG')
    cleaned = DashboardServer._campaign_logo_png_bytes(buf.getvalue())
    assert cleaned is not None
    assert Image.open(BytesIO(cleaned)).getpixel((0, 0))[3] < 128
    # Second call is served from the content-hash cache with same result.
    assert DashboardServer._campaign_logo_png_bytes(
        buf.getvalue()) == cleaned


async def test_company_logo_white_background_served_transparent(db):
    import base64
    from io import BytesIO
    from PIL import Image, ImageDraw
    src = Image.new('RGB', (120, 70), (255, 255, 255))
    draw = ImageDraw.Draw(src)
    draw.rounded_rectangle([25, 12, 95, 58], radius=8, fill=(200, 0, 0))
    buf = BytesIO()
    src.save(buf, format='PNG')
    server, _counters = await _campaign_stub_server(db)
    async with TestClient(TestServer(server._app())) as http:
        saved = await (await http.post('/api/company-logo', json={
            'filename': 'badge.png', 'content_type': 'image/png',
            'data': base64.b64encode(buf.getvalue()).decode()})).json()
        assert saved['saved'] is True
        resp = await http.get(saved['logo_url'])
        assert resp.status == 200 and resp.content_type == 'image/png'
        served = Image.open(BytesIO(await resp.read())).convert('RGBA')
        # Served trimmed with the white background removed.
        assert served.width < 120
        assert served.getpixel((0, 0))[3] < 128


def test_dashboard_campaign_ui_present():
    '''Campaign Studio: create view, phase stepper, preview, saved list.'''
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    for marker in ('data-nav="campaigns"', 'render:renderCampaigns',
                   'renderCampaigns', 'id="campPrompt"',
                   'What do you want to promote?', 'Generate Campaign',
                   'id="campPhases"', 'renderCampPhases',
                   'id="campPreview"', 'campPreviewHtml',
                   'data-act="camp-generate"', 'data-act="camp-retry"',
                   'data-act="camp-approve"', 'data-act="camp-save-draft"',
                   'data-act="camp-image-regen"',
                   'data-act="camp-saved-open"', 'Saved Campaigns',
                   'camp-use-btn', 'data-act="camp-use-broadcast"',
                   'useCampaignInBroadcast', 'campBroadcastText',
                   'previewCampSaved', 'CAMP_PHASES',
                   'Understanding Request', 'Final Compilation',
                   'id="campLinks"', 'id="campLinksEdit"', 'campLinksText',
                   'data-act="camp-logo-save"', 'saveCompanyLogo',
                   'logoSavePick', 'id="campLogoFile"', '🔗'):
        assert marker in html, marker
    assert 'Hashtags' not in html
    assert 'campHashtags' not in html
    assert '.camp-logo-overlay' in html
    assert 'background:rgba(255,255,255,.82)' not in html
    # Save company logo must always be clickable (never disabled-rendered).
    assert "logoFile?'':'disabled'" not in html


async def test_dashboard_model_test_connection(api, db):
    '''POST /api/models/test probes an OpenAI-compatible /models endpoint.'''
    from aiohttp import web

    async def models_ep(request):
        return web.json_response({'data': [{'id': 'test-model'}]})

    app = web.Application()
    app.router.add_get('/v1/models', models_ep)
    async with TestServer(app) as srv:
        base = str(srv.make_url('/v1')).rstrip('/')
        ok = await (await api.post('/api/models/test', json={
            'base_url': base, 'model': 'test-model',
            'api_key': 'k'})).json()
        assert ok['connected'] is True and ok['found'] is True
        missing = await (await api.post('/api/models/test', json={
            'base_url': base, 'model': 'nope', 'api_key': 'k'})).json()
        assert missing['connected'] is True and missing['found'] is False
    down = await (await api.post('/api/models/test', json={
        'base_url': 'http://127.0.0.1:9/v1', 'model': 'x',
        'api_key': 'k'})).json()
    assert down['connected'] is False


def test_dashboard_chat_reply_ui_present():
    '''Dashboard chat: reply button, reply bar, quote and time rendering.'''
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    for marker in ('id="replyBar"', 'data-act="chat-reply"', 'chat-reply-cancel',
                   'chat-quote', 'msg-time', 'payload.reply_to=state.replyTo',
                   'fmtChatTime', 'visibleChatMessages', 'msg-summary-divider',
                   'renderUserChat', 'userChatBody', 'user-chat-send', 'userChatInput'):
        assert marker in html, marker


def test_dashboard_studio_creator_ui_present():
    '''AI Studio chat is a ChatGPT-style thread/composer and Images is a
    Leonardo/Midjourney-style console + creations grid.'''
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    for marker in ('chat-thread', 'chat-empty', 'ce-chip',
                   'data-act="chat-suggest"', 'data-act="chat-jump"',
                   'id="chatJump"', 'class="composer"', 'compose-foot',
                   'Ask anything', 'img-workspace', 'img-console',
                   'img-feed', 'img-grid', 'img-thumb', 'img-hover',
                   'img-card-meta', 'img-empty', 'data-act="img-idea"',
                   'data-act="img-ratio"', 'ratio-chip', 'syncImgRatioChips',
                   'data-act="img-reuse"', 'makeImageCard',
                   'id="imgGenBtn"', 'setImgGeneratingUI', 'Creations',
                   'Generate image'):
        assert marker in html, marker
    assert 'class="card chat-card"' in html  # chat card keeps its layout shell


def test_dashboard_liquid_glass_ui_present():
    '''Liquid-glass ambient backdrop + frosted surfaces; the chat card uses
    the normal glass colours with classic tinted message bubbles.'''
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    for marker in ('liquid glass', '.bg::before',
                   'mix-blend-mode:screen',
                   'blur(24px) saturate(175%) brightness(.82)',
                   '.chat-thread .msg .bubble{width:fit-content',
                   'border-radius:15px 15px 15px 5px',
                   'background:linear-gradient(135deg,rgba(14,165,233,.28)',
                   '.chat-body{background:transparent}',
                   '.chat-thread .msg-time{color:#a8b3cc;opacity:1}',
                   'prefers-reduced-transparency:reduce'):
        assert marker in html, marker
    # ChatGPT-style plain (transparent) bubbles and the dark chat scrim are gone
    assert 'background:transparent;border-radius:0' not in html
    assert 'brightness(.72) contrast(1.08)' not in html


def test_dashboard_dark_liquid_glass_theme_present():
    '''Dashboard stays on the dark theme with liquid-glass surfaces:
    dark variables/ambient, classic bubbles, glassy chat chrome and a
    shining send button. The light iOS theme is not present.'''
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    for marker in ('--bg:#070910', '--text:#eef2ff',
                   'mix-blend-mode:screen',
                   'blur(24px) saturate(175%) brightness(.82)',
                   '.chat-thread .msg .bubble{width:fit-content',
                   'background:linear-gradient(135deg,rgba(14,165,233,.28)',
                   'chat chrome: liquid glass head/compose + shining send',
                   'linear-gradient(180deg,rgba(10,14,24,.45),rgba(8,11,20,.62))',
                   'animation:sendShine 2.8s ease-in-out infinite',
                   '@keyframes sendGlow'):
        assert marker in html, marker
    assert 'iOS Liquid Glass (light theme)' not in html
    assert '--text:#1b2740' not in html
    assert 'mix-blend-mode:normal' not in html


async def test_dashboard_chat_shows_full_history_after_compaction(api, db):
    '''GET /api/chat merges the archive ahead of the compacted live history.'''
    await db.archive_history(-999, [
        {'role': 'user', 'content': 'old question',
         'ts': '2026-12-11T09:00:00+00:00'},
        {'role': 'assistant', 'content': 'old answer',
         'ts': '2026-12-11T09:01:00+00:00'}])
    await db.save_history(-999, [
        {'role': 'system', 'content': 'sys'},
        {'role': 'assistant', 'content': '<Conversation summary>: rolled up facts'},
        {'role': 'user', 'content': 'recent question',
         'ts': '2026-12-11T10:00:00+00:00'}])
    data = await (await api.get('/api/chat')).json()
    texts = [m['text'] for m in data['messages']]
    assert texts.index('old question') < texts.index('recent question')
    assert 'old answer' in texts
    assert any(t.startswith('<Conversation summary>') for t in texts)


def test_complete_prompt_example_loads_human_parameters():
    '''The complete example carries every canonical section and human-chat control parameter.'''
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    for marker in ('## Greeting', '## Persona', '## Environment & Situation',
                   '## Objective', '## Speaking Style Rules', '## Facts',
                   '## Conversation Guidelines', '## Guardrails',
                   'Priority: Guardrails override every other section',
                   'Keep replies short: normally one line',
                   'Use natural Hinglish',
                   'Never promise guaranteed profit'):
        assert marker in html, marker
    with open('sirchatalot/dashboard.py', 'r', encoding='utf-8') as f:
        assert 'split_replies (bool' in f.read()
    assert 'id="behSplitReplies"' in html
    assert 'Autosave settings toggles' in html


async def test_model_connect_persists_and_preserves_key(api, db):
    '''Connecting a model persists it and a blank key never overwrites it.'''
    import json

    from sirchatalot.dashboard import load_overrides
    body = {'name': 'local', 'model': 'qwen35-9b-mtp',
            'base_url': 'http://127.0.0.1:18436/v1', 'api_key': 'secret123',
            'vision': True, 'tools': True,
            'chat_template_kwargs': {'enable_thinking': False}}
    response = await api.post('/api/models/connect', json=body)
    assert response.status == 200
    data = await (await api.get('/api/models')).json()
    local = next(m for m in data['models'] if m['name'] == 'local')
    assert local['model'] == 'qwen35-9b-mtp'
    assert local['base_url'] == 'http://127.0.0.1:18436/v1'
    assert local['vision'] is True and local['tools'] is True
    assert 'api_key' not in local  # credentials are never exposed by the API
    # Reconnecting from the (key-blank) prefilled form keeps the saved key
    response = await api.post('/api/models/connect',
                              json={**body, 'api_key': ''})
    assert response.status == 200
    overrides = await load_overrides(db)
    saved = next(m for m in overrides['models'] if m['name'] == 'local')
    assert saved['api_key'] == 'secret123'
    assert saved['vision'] is True
    # Reconnecting without template kwargs must not wipe them (the form
    # has no such field; losing enable_thinking=false tripled latency).
    assert saved['chat_template_kwargs'] == {'enable_thinking': False}
    json.dumps(overrides)  # persisted payload stays JSON-serializable

    # Renaming the model (same endpoint + model id, new name, blank key)
    # replaces it in place: the old name must not resurface after a
    # refresh/restart, the key carries over, and default follows.
    response = await api.post('/api/models/connect', json={
        **body, 'name': 'my-qwen', 'api_key': ''})
    assert response.status == 200
    data = await (await api.get('/api/models')).json()
    names = [m['name'] for m in data['models']]
    assert 'my-qwen' in names and 'local' not in names
    assert data['default'] == 'my-qwen'
    overrides = await load_overrides(db)
    assert [m['name'] for m in overrides['models']] == ['my-qwen']
    assert overrides['models'][0]['api_key'] == 'secret123'
    assert overrides['models'][0]['chat_template_kwargs'] == \
        {'enable_thinking': False}
    assert overrides['default_model'] == 'my-qwen'
    # A fresh config + apply_overrides (the restart path) keeps the name.
    from sirchatalot.dashboard import apply_overrides
    fresh = make_config()
    await apply_overrides(fresh, db)
    fresh_names = [m.name for m in fresh.models]
    assert 'my-qwen' in fresh_names and 'local' not in fresh_names
    assert fresh.default_model == 'my-qwen'


async def test_model_same_link_shares_key_and_per_user_selection(api, db,
                                                                monkeypatch,
                                                                tmp_path):
    '''Same endpoint link = same shared API key for every model/user.
    A blank key on a new model inherits the link's saved key; saving a
    key persists it to all same-link models (survives restart); a user's
    own model selection never changes anyone else's.'''
    from sirchatalot.dashboard import apply_overrides, load_overrides

    monkeypatch.chdir(tmp_path)  # credentials endpoint writes ./.env
    link = 'http://127.0.0.1:18436/v1'
    r = await api.post('/api/models/connect', json={
        'name': 'local', 'model': 'qwen-a', 'base_url': link,
        'api_key': 'secret123'})
    assert r.status == 200
    # Different model id, same link, blank key -> inherits the saved key.
    r = await api.post('/api/models/connect', json={
        'name': 'other', 'model': 'qwen-b', 'base_url': link, 'api_key': ''})
    assert r.status == 200
    overrides = await load_overrides(db)
    by_name = {m['name']: m for m in overrides['models']}
    assert by_name['local']['api_key'] == 'secret123'
    assert by_name['other']['api_key'] == 'secret123'
    assert by_name['other']['model'] == 'qwen-b'

    # Saving a key for one model updates every same-link model, persisted.
    r = await api.post('/api/models/credentials',
                       json={'name': 'local', 'api_key': 'shared42'})
    assert r.status == 200
    data = await r.json()
    assert set(data['shared_with']) == {'local', 'other'}
    overrides = await load_overrides(db)
    by_name = {m['name']: m for m in overrides['models']}
    assert by_name['local']['api_key'] == 'shared42'
    assert by_name['other']['api_key'] == 'shared42'

    # Restart path: fresh config + overrides keeps the shared key.
    fresh = make_config()
    await apply_overrides(fresh, db)
    assert fresh.model_spec('local').api_key == 'shared42'
    assert fresh.model_spec('other').api_key == 'shared42'

    # Per-user selection is personal: user 555 switches, default/admin
    # (and therefore every other user) keep the shared default model.
    r = await api.post('/api/models/select',
                       json={'model': 'local', 'user_id': 555})
    assert r.status == 200
    assert await db.get_selected_model(555) == 'local'
    assert await db.get_selected_model(999) is None
    data = await (await api.get('/api/models')).json()
    assert data['default'] == 'other'  # last connected became default


async def test_audience_attention_unread_lifecycle(api, db):
    '''Incoming private queries bump unread (red dot/badge), the
    attention endpoint reports them, and opening the user clears them.'''
    await db.set_user_identity(777, 'Rohan', 'rohan', private=True)
    rec = await db.record_user_query(777, 'minimum deposit kitna hai?')
    assert rec['unread_count'] == 1 and rec['should_notify'] is True
    rec = await db.record_user_query(777, 'join link do')
    assert rec['unread_count'] == 2
    assert rec['last_query_preview'] == 'join link do'

    data = await (await api.get('/api/users')).json()
    me = next(u for u in data['users'] if u['id'] == '777')
    assert me['unread_count'] == 2 and me['has_query'] is True
    assert me['last_query_preview'] == 'join link do'

    att = await (await api.get('/api/audience/attention')).json()
    assert att['waiting_users'] == 1 and att['unread_messages'] == 2
    assert att['users'][0]['id'] == '777'

    detail = await (await api.get('/api/users/777')).json()
    assert detail['user']['unread_count'] == 0
    assert detail['user']['unread_cleared'] == 2
    att = await (await api.get('/api/audience/attention')).json()
    assert att['waiting_users'] == 0 and att['unread_messages'] == 0


async def test_user_query_pings_admin_once_per_burst(db):
    '''First private message from a user pings admins on Telegram
    ("please check"); a second message inside the throttle does not.'''
    from types import SimpleNamespace

    from sirchatalot.tg.auth import _record_query_and_notify

    cfg = make_config(telegram={'token': 't', 'admin_id': 999})
    services = SimpleNamespace(cfg=cfg, db=db)
    sent = []

    class Bot:
        async def send_message(self, chat_id, text):
            sent.append((chat_id, text))

    context = SimpleNamespace(bot=Bot())
    user = SimpleNamespace(id=777, full_name='Rohan', username='rohan',
                           is_bot=False)
    update = SimpleNamespace(
        message=SimpleNamespace(text='scam hai kya?', caption=None),
        effective_message=SimpleNamespace(text='scam hai kya?', caption=None),
        effective_user=user,
        effective_chat=SimpleNamespace(type='private'))
    await _record_query_and_notify(update, context, services)
    assert len(sent) == 1 and sent[0][0] == 999
    assert 'Rohan' in sent[0][1] and 'please check' in sent[0][1]
    assert 'scam hai kya?' in sent[0][1]
    # Burst continues: counter still bumps, but no second admin ping.
    await _record_query_and_notify(update, context, services)
    assert len(sent) == 1
    assert int((await db.collection('users').find_one(
        {'_id': 777}))['admin_unread_count']) == 2
    # Admins themselves never raise an alert.
    admin_update = SimpleNamespace(
        message=SimpleNamespace(text='hi', caption=None),
        effective_message=SimpleNamespace(text='hi', caption=None),
        effective_user=SimpleNamespace(id=999, full_name='Boss',
                                       username='boss', is_bot=False),
        effective_chat=SimpleNamespace(type='private'))
    await _record_query_and_notify(admin_update, context, services)
    assert len(sent) == 1


async def test_model_update_propagates_live_to_other_bot_runtimes(db):
    '''Multi-bot: updating the model link/default on one bot account
    immediately reflects in every other running bot (cfg + registry),
    not only after a restart.'''
    from sirchatalot.config import ModelSpec
    from sirchatalot.multi_bot import BotRuntime

    cfg = make_config(telegram={'token': 't', 'admin_id': 999})
    other_cfg = cfg.model_copy(deep=True)
    server = DashboardServer(db, cfg, FakeApplication())
    runtime = BotRuntime('other1', {}, cfg=other_cfg, db=db,
                         application=FakeApplication(), status='active')
    server._bot_manager.runtimes['other1'] = runtime

    cfg.models = [m for m in cfg.models if m.name != 'shared-x'] + [
        ModelSpec(name='shared-x', model='m-x', api_key='k2',
                  base_url='http://127.0.0.1:9/v1', tools=True)]
    cfg.default_model = 'shared-x'
    synced = await server._propagate_models_to_all_bots()
    assert synced == 1
    assert other_cfg.default_model == 'shared-x'
    assert other_cfg.model_spec('shared-x').base_url == 'http://127.0.0.1:9/v1'
    services = runtime.application.bot_data['services']
    assert services.registry.default == 'shared-x'
    assert 'shared-x' in services.registry.engines


async def test_get_setting_light_excludes_heavy_fields(db):
    '''Light setting reads never pull heavy subfields (media bytes) over
    the wire, and writes invalidate the light cache.'''
    await db.set_setting('bigdoc', {
        'enabled': True, 'size': 1000,
        'media': {'data': 'x' * 5000, 'filename': 'a.png',
                  'content_type': 'image/png'}})
    light = await db.get_setting_light(
        'bigdoc', exclude=('value.media.data',))
    assert light['enabled'] is True and light['size'] == 1000
    assert light['media']['filename'] == 'a.png'
    assert 'data' not in light['media']
    full = await db.get_setting('bigdoc')
    assert full['media']['data'] == 'x' * 5000
    await db.set_setting('bigdoc', {
        'enabled': False,
        'media': {'data': 'y', 'filename': 'b.png'}})
    light = await db.get_setting_light(
        'bigdoc', exclude=('value.media.data',))
    assert light['enabled'] is False
    assert light['media']['filename'] == 'b.png'


async def test_set_user_identity_skips_unchanged_writes(db):
    '''Repeated identity stamps (every Telegram message) skip the Mongo
    write when nothing changed; a real change still writes.'''
    await db.set_user_identity(4242, 'Asha', 'asha', private=True)
    first = (await db.collection('users').find_one(
        {'_id': 4242}))['private_seen_at']
    await db.set_user_identity(4242, 'Asha', 'asha', private=True)
    second = (await db.collection('users').find_one(
        {'_id': 4242}))['private_seen_at']
    assert second == first
    await db.set_user_identity(4242, 'Asha Sharma', 'asha', private=True)
    doc = await db.collection('users').find_one({'_id': 4242})
    assert doc['full_name'] == 'Asha Sharma'
    # Changing back writes again (cache holds the latest identity).
    await db.set_user_identity(4242, 'Asha', 'asha', private=True)
    doc = await db.collection('users').find_one({'_id': 4242})
    assert doc['full_name'] == 'Asha'


async def test_payment_overlay_state_light_and_size(db):
    '''overlay_state (polled by the dashboard) reports metadata + byte
    size from the light read, without needing the image bytes.'''
    import base64

    from sirchatalot.payment_screenshot import PaymentScreenshotService

    svc = PaymentScreenshotService(db)
    png = b'\x89PNG\r\n\x1a\n' + b'\x00' * 40
    upload = 'data:image/png;base64,' + base64.b64encode(png).decode()
    await svc.save_overlay(upload, 'stamp.png')
    stored = await db.get_setting('payment_screenshot_overlay')
    assert stored['size'] == len(png)
    state = await svc.overlay_state()
    assert state['mode'] == 'custom' and state['size'] == len(png)
    assert state['filename'] == 'stamp.png'
    assert 'raw' not in state
    # Legacy doc without the size field: state backfills it once.
    legacy = {k: v for k, v in stored.items() if k != 'size'}
    await db.set_setting('payment_screenshot_overlay', legacy)
    state = await svc.overlay_state()
    assert state['size'] == len(png)
    stored = await db.get_setting('payment_screenshot_overlay')
    assert stored['size'] == len(png)


async def test_navi_phonepe_fixed_actual_size_despite_overlay(db):
    '''Navi/PhonePe templates have a locked actual size (412x915): the
    capture viewport is fixed for them (never the random device pool)
    and their .page markup is fixed-px, so changing the stamp/overlay
    can never change the template UI size. The injected stamp itself
    lives in a fixed-size contained box.'''
    from pathlib import Path

    from sirchatalot.payment_screenshot import (
        FIXED_TEMPLATE_VIEWPORTS, SnapshotEngine, fixed_viewport_for_template)

    base = Path('web/payment_screenshot/templates')
    navi = base / 'navi' / 'navi_payment.html'
    phonepe = base / 'phonepe' / 'phonepe_payment.html'
    gpay = base / 'google_pay' / 'gpay_dark.html'

    assert FIXED_TEMPLATE_VIEWPORTS['navi'] == {'width': 412, 'height': 915}
    assert FIXED_TEMPLATE_VIEWPORTS['phonepe'] == {'width': 412, 'height': 915}
    assert fixed_viewport_for_template(navi) == {'width': 412, 'height': 915}
    assert fixed_viewport_for_template(phonepe) == {'width': 412, 'height': 915}
    assert fixed_viewport_for_template(gpay) is None

    # Device options for locked templates ignore the random pool.
    engine = SnapshotEngine.__new__(SnapshotEngine)
    engine._playwright = None
    for path in (navi, phonepe):
        opts = engine._device_options(path)
        assert opts['viewport'] == {'width': 412, 'height': 915}
        assert opts['device_scale_factor'] == 2

    # Template markup itself is fixed-px (no viewport-relative sizing).
    for path in (navi, phonepe):
        html = path.read_text(encoding='utf-8')
        assert 'width: 412px;' in html
        assert 'height: 915px;' in html
        assert '100vh' not in html and '100dvh' not in html

    # Stamp overlay is contained in a fixed square box: the overlay
    # image's own dimensions can never stretch the page layout.
    src = Path('sirchatalot/payment_screenshot.py').read_text(encoding='utf-8')
    assert 'object-fit:contain' in src
    assert "'height:' + size + 'px'" in src
    assert "'height:auto'" not in src


async def test_payment_broadcast_stream_prepares_first(api, db, monkeypatch):
    '''Payment streams prepare the NDJSON response BEFORE generating
    images (long generation + heartbeats instead of a gateway 502),
    and stream validation failures arrive as error events.'''
    import json as _json
    from types import SimpleNamespace

    from sirchatalot.payment_screenshot import PaymentScreenshotService

    async def fake_generate(self, template_id=None, config=None):
        return {
            'jpeg': b'\xff\xd8\xff\xd9',
            'image': 'data:image/jpeg;base64,/9j/2Q==',
            'caption': 'stream caption',
            'transaction': {'receiver_name': 'Test'},
            'template': {'id': template_id or 'random', 'label': 'Test'},
        }

    monkeypatch.setattr(PaymentScreenshotService, 'generate', fake_generate)
    sent_photos = []

    async def fake_send_photo(self, **kwargs):
        sent_photos.append(kwargs)
        return SimpleNamespace(message_id=5)

    monkeypatch.setattr(type(api.fake_bot), 'send_photo', fake_send_photo)
    await api.post('/api/groups', json={'chat_id': '-100', 'title': 'A'})

    resp = await api.post('/api/broadcasts/stream', json={
        'actor_id': 999, 'kind': 'payment_screenshot',
        'payment_screenshot': True, 'payment_template': 'all',
        'payment_batch': True, 'batch_limit': 2, 'text': 'cap',
        'group_ids': ['-100'], 'audience': 'groups'})
    assert resp.status == 200
    assert resp.content_type == 'application/x-ndjson'
    events = [_json.loads(ln) for ln in (await resp.text()).splitlines()
              if ln.strip()]
    assert events[-1]['type'] == 'result'
    assert events[-1]['result']['sent'] == 1
    assert not any(e['type'] == 'error' for e in events)
    assert len(sent_photos) == 2

    bad = await api.post('/api/broadcasts/stream', json={
        'actor_id': 999, 'kind': 'payment_screenshot',
        'payment_screenshot': True, 'payment_template': 'missing',
        'group_ids': ['-100'], 'audience': 'groups'})
    assert bad.status == 200
    bad_events = [_json.loads(ln) for ln in (await bad.text()).splitlines()
                  if ln.strip()]
    assert bad_events and bad_events[-1]['type'] == 'error'
    assert 'not found' in bad_events[-1]['error']


def test_capture_concurrency_adapts_to_ram(monkeypatch):
    '''Low-RAM hosts (Render free 512MB) stay sequential — parallel
    Chromium pages there OOM-killed the process mid-broadcast.'''
    import sirchatalot.payment_screenshot as ps

    monkeypatch.setenv('SIRCHATALOT_CAPTURE_CONCURRENCY', '2')
    assert ps.default_capture_concurrency() == 2
    monkeypatch.delenv('SIRCHATALOT_CAPTURE_CONCURRENCY')

    def fake_sysconf(name, _pages):
        def _sc(key):
            return {'SC_PAGE_SIZE': 4096,
                    'SC_PHYS_PAGES': _pages}[key]
        return _sc

    monkeypatch.setattr(ps.os, 'sysconf', fake_sysconf(None, 131072),
                        raising=False)
    assert ps.default_capture_concurrency() == 1   # 512 MB
    monkeypatch.setattr(ps.os, 'sysconf', fake_sysconf(None, 524288))
    assert ps.default_capture_concurrency() == 2   # 2 GB
    monkeypatch.setattr(ps.os, 'sysconf', fake_sysconf(None, 2097152))
    assert ps.default_capture_concurrency() == 3   # 8 GB


def test_capture_concurrency_uses_cgroup_limit(monkeypatch):
    '''sysconf reports HOST ram inside containers; the cgroup limit
    (Render free = 512MB) must win so low-RAM protections engage.'''
    import sirchatalot.payment_screenshot as ps

    monkeypatch.delenv('SIRCHATALOT_CAPTURE_CONCURRENCY', raising=False)
    monkeypatch.setattr(ps, '_cgroup_memory_limit_bytes',
                        lambda: 512 * 1024 * 1024)
    assert ps.default_capture_concurrency() == 1
    monkeypatch.setattr(ps, '_cgroup_memory_limit_bytes',
                        lambda: 8 * 1024 ** 3)
    assert ps.default_capture_concurrency() == 3


async def test_capture_routes_to_subprocess_on_low_ram(monkeypatch):
    '''Low-RAM hosts route captures to the isolated subprocess worker;
    the disable env flag routes back in-process.'''
    from pathlib import Path

    from sirchatalot.payment_screenshot import SnapshotEngine

    engine = SnapshotEngine()

    async def fake_subprocess(html, template, overlay=None):
        return b'via-subprocess'

    async def fake_inprocess(html, template, overlay=None):
        return b'in-process'

    monkeypatch.setattr(engine, '_capture_subprocess', fake_subprocess)
    monkeypatch.setattr(engine, '_capture_inprocess', fake_inprocess)
    monkeypatch.setenv('SIRCHATALOT_CAPTURE_CONCURRENCY', '1')
    monkeypatch.delenv('SIRCHATALOT_CAPTURE_SUBPROCESS', raising=False)
    out = await engine.capture('<html/>', Path('tpl.html'))
    assert out == b'via-subprocess'
    monkeypatch.setenv('SIRCHATALOT_CAPTURE_SUBPROCESS', '0')
    out = await engine.capture('<html/>', Path('tpl.html'))
    assert out == b'in-process'
    await engine.close()


async def test_overlay_record_cached_and_invalidated(db):
    '''overlay_record decodes once and serves the cached copy within
    the TTL (batch memory), and save/remove invalidate it.'''
    import base64

    from sirchatalot.payment_screenshot import PaymentScreenshotService

    svc = PaymentScreenshotService(db)
    first = await svc.overlay_record()
    assert first is not None and first.get('raw')
    second = await svc.overlay_record()
    assert second is first
    png = b'\x89PNG\r\n\x1a\n' + b'\x00' * 32
    await svc.save_overlay(
        'data:image/png;base64,' + base64.b64encode(png).decode(),
        'stamp.png')
    third = await svc.overlay_record()
    assert third is not first and third['raw'] == png
    await svc.remove_overlay()
    assert await svc.overlay_record() is None


async def test_indian_data_pools_fresh_every_generation():
    '''1000+ realistic Indian profiles in backend pools: names almost
    never repeat across generations, UPIs use real-world styles, and
    account numbers match each bank's realistic digit length.'''
    import re

    from sirchatalot.indian_data import (
        BANK_ACCOUNT_LENGTHS, name_combination_count)
    from sirchatalot.payment_screenshot import IndianDataGenerator

    assert name_combination_count() >= 9000
    gen = IndianDataGenerator()
    names = [gen.generate_indian_name() for _ in range(400)]
    assert len(set(names)) >= 350
    upis = [gen.generate_upi_id(n) for n in names]
    assert len(set(upis)) >= 350
    assert all(re.fullmatch(r'[a-z0-9][a-z0-9._-]*@[a-z]+', u) for u in upis)
    mobiles = [gen.generate_mobile_number() for _ in range(50)]
    assert all(re.fullmatch(r'[6-9]\d{9}', m) for m in mobiles)
    for bank, length in BANK_ACCOUNT_LENGTHS.items():
        acct = gen.generate_account_number(bank)
        assert acct.isdigit() and len(acct) == length and acct[0] != '0'
    txn = gen.generate_complete_transaction({
        'receiver_mode': 'random', 'payer_mode': 'random',
        'receiver_upi_mode': 'random', 'amount_min': 300,
        'amount_max': 1000, 'amount_rounding': 'hundreds'}, app='phonepe')
    assert len(txn['receiver_account']) == \
        BANK_ACCOUNT_LENGTHS[txn['receiver_bank']]
    assert len(txn['payer_account']) == \
        BANK_ACCOUNT_LENGTHS[txn['payer_bank']]
    assert '@' in txn['receiver_upi'] and '@' in txn['payer_upi']
    assert len(txn['receiver_ifsc']) == 11
    assert txn['receiver_account'][-4:].isdigit()


async def test_payment_schedule_edit_preserves_identity_and_batch(api, db):
    '''Editing a payment schedule (same id) updates time/template/
    batch_limit in place, preserving created_at/last_run_at; a chosen
    template + batch stays THAT template (not all-templates).'''
    from sirchatalot.payment_screenshot import list_templates

    tpl_id = list_templates()[0]['id']
    created = await (await api.post('/api/schedule', json={
        'hour': 9, 'minute': 30, 'date': '2026-12-31', 'timezone': 'Asia/Kolkata',
        'kind': 'payment_screenshot', 'payment_screenshot': True,
        'payment_template': tpl_id, 'payment_batch': True, 'batch_limit': 5,
        'text': 'Edit me', 'group_ids': ['-100'], 'user_ids': [],
        'all_users': False, 'audience': 'groups', 'verified_only': False,
        'notify_admin': True, 'enabled': True, 'interval_minutes': 0})).json()
    entry = created['schedule']
    assert entry['payment_template'] == tpl_id
    assert entry['payment_batch'] is True
    assert entry['batch_limit'] == 5

    edited = await (await api.post('/api/schedule', json={
        **entry, 'hour': 18, 'minute': 45, 'date': '', 'batch_limit': 3,
        'text': 'Edited caption'})).json()
    upd = edited['schedule']
    assert upd['id'] == entry['id']
    assert upd['hour'] == 18 and upd['minute'] == 45
    assert upd['text'] == 'Edited caption'
    assert upd['batch_limit'] == 3
    assert upd['payment_template'] == tpl_id
    assert upd['payment_batch'] is True
    assert upd['created_at'] == entry['created_at']
    assert upd['last_run_at'] == entry['last_run_at']
    schedules = (await (await api.get('/api/schedule')).json())['schedules']
    assert sum(1 for s in schedules if s['id'] == entry['id']) == 1


async def test_dashboard_responses_gzip_compressed(api):
    '''HTML/JSON dashboard responses are gzipped when the client
    accepts it (480 KB page / 126 KB users payload were uncompressed),
    and decompress transparently to the same content.'''
    plain = await api.get('/', headers={'Accept-Encoding': 'identity'})
    assert plain.status == 200
    gz = await api.get('/', headers={'Accept-Encoding': 'gzip'})
    assert gz.status == 200
    assert gz.headers.get('Content-Encoding') == 'gzip'
    text = await gz.text()
    assert 'SirChatalot' in text


async def test_ensure_primary_bot_throttled_between_checks(db):
    '''ensure_primary_bot (called on every dashboard request) must not
    hit Mongo every time: successful checks throttle for 60s, then the
    self-healing re-check runs again.'''
    from sirchatalot.multi_bot import PRIMARY_BOT_ID, BotManager

    cfg = make_config(telegram={'token': 't', 'admin_id': 999})
    manager = BotManager(db, cfg, None, db)
    doc = await manager.ensure_primary_bot()
    assert doc and doc['_id'] == PRIMARY_BOT_ID
    await manager.coll().delete_one({'_id': PRIMARY_BOT_ID})
    again = await manager.ensure_primary_bot()
    assert again and again.get('_id') == PRIMARY_BOT_ID
    assert await manager.coll().find_one(
        {'_id': PRIMARY_BOT_ID}) is None  # throttled: no re-seed yet
    manager._primary_checked_at = 0.0
    await manager.ensure_primary_bot()
    assert await manager.coll().find_one(
        {'_id': PRIMARY_BOT_ID}) is not None


async def test_welcome_media_file_id_reuse_and_persist(db):
    '''Welcome media uploads ONCE: the Telegram file_id is persisted
    and later sends re-use it without transferring the media bytes.'''
    import base64
    from types import SimpleNamespace

    from sirchatalot import welcome as wm

    png = b'\x89PNG\r\n\x1a\n' + b'0' * 48
    media = {'data': base64.b64encode(png).decode(), 'filename': 'w.png',
             'content_type': 'image/png'}
    sent = []

    class Bot:
        async def send_photo(self, chat_id, photo, **kwargs):
            sent.append((chat_id, photo))
            return SimpleNamespace(
                message_id=9,
                photo=(SimpleNamespace(file_id='FID-WELCOME'),))

    bot = Bot()
    fid = await wm.send_media(bot, 555, media, caption='hi')
    assert fid == 'FID-WELCOME'
    fid2 = await wm.send_media(
        bot, 555, {**media, 'file_id': 'FID-WELCOME'}, caption='hi2')
    assert fid2 is True
    assert sent[1][1] == 'FID-WELCOME'  # file_id string, not an upload

    await db.set_setting(
        wm.PRIVATE_WELCOME_KEY,
        {'enabled': True, 'text': 'Welcome {first_name}', 'media': media})
    user = SimpleNamespace(id=909090, first_name='Asha', last_name='',
                           username='asha', is_bot=False)
    assert await wm.maybe_send_private_welcome(db, bot, user) is True
    doc = await db.collection('settings').find_one(
        {'_id': f'cfg:{wm.PRIVATE_WELCOME_KEY}'})
    assert doc['value']['media']['file_id'] == 'FID-WELCOME'

    gid = '-1001'
    await db.collection(wm.GROUP_WELCOMES).insert_one({
        '_id': gid, 'enabled': True, 'text': 'G',
        'media': {**media, 'file_id': 'FID-G'}})
    gdoc = await wm.get_group_welcome_for_send(db, -1001)
    assert gdoc['media']['file_id'] == 'FID-G'
    assert 'data' not in gdoc['media']  # light: no megabytes fetched


async def test_broadcast_reuses_telegram_file_id(db):
    '''Media broadcasts upload once: after the first successful send,
    later targets receive the Telegram file_id instead of the bytes.'''
    from io import BytesIO
    from types import SimpleNamespace

    import sirchatalot.broadcasts as bc

    center, persona, groups, cfg = make_center(db)
    await groups.register('-100999000', title='T', verified=True)
    sent = []

    class FakeBot:
        async def send_photo(self, chat_id=None, photo=None, **kwargs):
            sent.append((chat_id, photo))
            return SimpleNamespace(
                message_id=1,
                photo=(SimpleNamespace(file_id='FID-BC'),))

    await db.set_user_identity(777001, 'One', 'one', private=True)
    await db.set_user_identity(777002, 'Two', 'two', private=True)
    svc = bc.BroadcastService(db, groups, center, FakeBot())
    media = BytesIO(b'jpeg-bytes')
    media.name = 'p.jpg'
    result = await svc.send(
        actor_id=999, kind='photo', text='hi', media=media,
        group_ids=['-100999000'], user_ids=[777001, 777002], audience='all')
    assert result['sent'] == 3 and result['failed'] == 0
    assert not isinstance(sent[0][1], str)  # first target: real upload
    assert [s[1] for s in sent[1:]] == ['FID-BC', 'FID-BC']


async def test_broadcast_album_reuses_file_ids(db):
    '''Album broadcasts likewise: photo file_ids captured from the
    first album are re-sent to later targets without re-uploading.'''
    from io import BytesIO
    from types import SimpleNamespace

    import sirchatalot.broadcasts as bc

    center, persona, groups, cfg = make_center(db)
    await groups.register('-100999000', title='T', verified=True)
    await groups.register('-100999001', title='T2', verified=True)
    sent = []

    class FakeBot:
        async def send_media_group(self, chat_id=None, media=None, **kwargs):
            sent.append((chat_id, [m.media for m in media]))
            return [SimpleNamespace(
                message_id=i + 1,
                photo=(SimpleNamespace(file_id=f'FID-A{i}'),))
                for i in range(len(media))]

    svc = bc.BroadcastService(db, groups, center, FakeBot())
    items = []
    for name in ('one.jpg', 'two.jpg'):
        stream = BytesIO(b'data-' + name.encode())
        stream.name = name
        items.append(stream)
    result = await svc.send(
        actor_id=999, kind='photo', text='album', media=items[0],
        media_list=items, group_ids=['-100999000', '-100999001'],
        audience='groups')
    assert result['sent'] == 2 and result['failed'] == 0
    assert not isinstance(sent[0][1][0], str)
    assert sent[1][1] == ['FID-A0', 'FID-A1']


async def test_broadcast_skips_never_started_and_marks_blocked(db):
    '''Real-data broadcasts: never-started (group-only) and blocked
    users are skipped up front with a skipped count, and a Forbidden
    delivery marks the user blocked so later broadcasts skip them.'''
    from telegram.error import Forbidden

    import sirchatalot.broadcasts as bc

    center, persona, groups, cfg = make_center(db)
    await db.set_user_identity(777001, 'Started', 'started', private=True)
    await db.set_user_identity(777002, 'GroupOnly', 'grouponly')
    await db.set_user_identity(777003, 'Blocked', 'blocked', private=True)
    await db.collection('users').update_one(
        {'_id': 777003}, {'$set': {'bot_blocked_at': '2026-12-27'}})
    await db.save_history(777004, [{'role': 'user', 'content': 'hi'}])
    sent = []

    class FakeBot:
        async def send_message(self, chat_id=None, text=None, **kwargs):
            sent.append(chat_id)
            from types import SimpleNamespace
            return SimpleNamespace(message_id=1)

    svc = bc.BroadcastService(db, groups, center, FakeBot())
    result = await svc.send(
        actor_id=999, kind='text', text='hi', audience='users',
        user_ids=[777001, 777002, 777003, 777004])
    # 777002 group-only, 777003 blocked, 777004 history-only (no
    # private_seen/welcome stamp, no replies) -> all skipped up front.
    assert result['sent'] == 1 and result['failed'] == 0
    assert result['skipped'] == 3
    assert sent == [777001]

    class BlockBot:
        async def send_message(self, chat_id=None, text=None, **kwargs):
            raise Forbidden('bot was blocked by the user')

    svc2 = bc.BroadcastService(db, groups, center, BlockBot())
    blocked_result = await svc2.send(
        actor_id=999, kind='text', text='hi', audience='users',
        user_ids=[777001])
    assert blocked_result['sent'] == 0 and blocked_result['failed'] == 1
    doc = await db.collection('users').find_one({'_id': 777001})
    assert doc.get('bot_blocked_at')
    # Next time the newly-blocked user is skipped before any send.
    result3 = await svc2.send(
        actor_id=999, kind='text', text='hi', audience='users',
        user_ids=[777001])
    assert result3['sent'] == 0 and result3['skipped'] == 1
    assert 'skipped' in result3['error']


async def test_users_payload_marks_blocked_not_dmable(api, db):
    '''can_dm (the broadcast-picker gate) is False for blocked users.'''
    await db.set_user_identity(777010, 'Blocky', 'blocky', private=True)
    await db.collection('users').update_one(
        {'_id': 777010}, {'$set': {'bot_blocked_at': '2026-12-27'}})
    # Profile without any private stamp (so _user_ids includes the id
    # before its history is saved below).
    await db.collection('users').insert_one(
        {'_id': 777011, 'full_name': 'Hist Only'})
    data = await (await api.get('/api/users')).json()
    me = next(u for u in data['users'] if u['id'] == '777010')
    assert me['can_dm'] is False
    # History-only users are DM-able in Audience but NOT bot-started
    # picker recipients until they have a private stamp or real replies.
    await db.save_history(777011, [{'role': 'user', 'content': 'hi'}])
    data = await (await api.get('/api/users')).json()
    hist_only = next(u for u in data['users'] if u['id'] == '777011')
    assert hist_only['can_dm'] is True
    assert hist_only['bot_started'] is False


def test_payment_single_section_and_confirm_overlay_markers():
    '''Payment Screenshot is ONE section with one template selector,
    no duplicate Templates card / single-send buttons, and the
    broadcast confirm overlay carries the final details.'''
    with open('web/dashboard.html', encoding='utf-8') as f:
        html = f.read()
    assert html.count('id="payDispatchCard"') == 1
    assert html.count('id="payTemplate"') == 1
    assert 'payTargetTemplate' not in html
    assert 'data-act="pay-send"' not in html
    assert 'payConfirmOverlay' in html
    assert 'openPayConfirm' in html
    assert 'payConfirmSummary' in html
    assert 'data-act="pay-confirm-open"' in html
    assert 'Confirm payment broadcast' in html
    # Review & broadcast button shows real per-target glowing progress
    # via the streaming endpoint (not a fake timer fill).
    assert 'paySetBtnProgress' in html
    assert 'postBroadcastStream({' in html
    assert 'confirmBtn' in html
    # Details live in an overlay now; main section keeps Amount only.
    assert 'id="payDetailsOverlay"' in html
    assert 'data-act="pay-details-open"' in html
    assert 'openPayDetails' in html
    assert html.count('id="payReceiverMode"') == 1
    assert html.count('id="payAmountMin"') == 1
    assert '<div class="comp-title">Details</div>' not in html
    # Sending mode + images-per-broadcast live in the Send-to section
    # (auto-saved on change, batch_limit sent with the broadcast).
    assert html.count('id="paySendMode"') == 1
    assert html.count('id="payBatchLimit"') == 1
    send_to_at = html.index('<div class="comp-title">Send to</div>')
    caption_at = html.index('id="payCaption"')
    mode_at = html.index('id="paySendMode"')
    assert send_to_at < mode_at < caption_at
    assert 'batch_limit:effCount' in html
    assert 'payEffectiveCount' in html
    # The single template selector now lives in the Send-to section,
    # before Sending mode, so any template can batch multiple images.
    template_at = html.index('id="payTemplate"')
    assert send_to_at < template_at < mode_at
    # Preview also has its own (synced) template selector above the
    # Generate preview button.
    assert html.count('id="payPreviewTemplate"') == 1
    preview_tpl_at = html.index('id="payPreviewTemplate"')
    generate_at = html.index('data-act="pay-generate"')
    assert preview_tpl_at < generate_at
    assert 'Template neeche Send-to section me choose karo' not in html
    # Scheduled tasks are editable in place (overlay editor).
    assert 'data-act="pay-sch-edit"' in html
    assert 'id="payEditOverlay"' in html
    assert 'openPayScheduleEdit' in html
    assert 'savePayScheduleEdit' in html
    assert 'Edit scheduled task' in html
    # Recipients: strict bot-started gate + per-bot draft storage.
    assert 'function isBcUser' in html
    assert 'function bcFormKey' in html
    assert 'u.can_dm===true&&u.bot_started===true' in html
    # Route race guard + broadcast must not load the studio chat first.
    assert '_viewSeq' in html
    assert 'skipChatLoad' in html
    assert 'viewIsCurrent' in html


def test_dashboard_efficiency_markers_present():
    '''Frontend efficiency markers: loadCore stamps the audience fetch
    time (no duplicate refetch) and the payment poll is adaptive.'''
    with open('web/dashboard.html', encoding='utf-8') as f:
        html = f.read()
    assert html.count('_audienceLoadedAt=Date.now()') >= 2
    assert 'pay._lastPollAt' in html
    with open('sirchatalot/dashboard.py', encoding='utf-8') as f:
        assert '_gzip_middleware' in f.read()


async def test_private_welcome_claim_render_and_send(db):
    '''Claim is once-only (atomic stamp), mention rendering escapes names,
    and disabled config never claims or sends.'''
    from types import SimpleNamespace

    from sirchatalot import welcome as wm
    user = SimpleNamespace(id=4242, first_name='A<lex', last_name='Sharma',
                           username='alex', is_bot=False)
    assert await wm.claim_private_welcome(db, 4242) is True
    assert await wm.claim_private_welcome(db, 4242) is False

    text, html_mode = wm.render_welcome_text(
        'Hi {mention} <b>{first_name}</b>', user=user)
    assert html_mode
    assert '<a href="tg://user?id=4242">A&lt;lex</a>' in text
    assert '<b>A&lt;lex</b>' in text
    text2, hm2 = wm.render_welcome_text('Hi {first_name} {username}', user=user)
    assert hm2 is False and text2 == 'Hi A<lex @alex'
    text3, _ = wm.render_welcome_text(
        '{group_name} {member_count}', user=user, group_name='G',
        member_count=128)
    assert text3 == 'G 128'
    # Literal \n sequences typed in the dashboard become real line breaks.
    text4, _ = wm.render_welcome_text(
        'Line one\\nLine two {first_name}', user=user)
    assert text4 == 'Line one\nLine two A<lex'

    class FakeBot:
        def __init__(self):
            self.sent = []

        async def send_message(self, chat_id, text=None, **kwargs):
            self.sent.append((chat_id, text, kwargs))

    bot1 = FakeBot()
    await wm.send_welcome(bot1, 555,
                          {'text': 'Welcome {first_name}!', 'media': None},
                          user=user)
    assert bot1.sent[0][1] == 'Welcome A<lex!' \
        and bot1.sent[0][2].get('parse_mode') is None

    # Disabled config: no claim, no send, normal chat unaffected.
    await db.set_setting('private_welcome',
                         {'enabled': False, 'text': 'Hi!', 'media': None})
    other = SimpleNamespace(id=777001, first_name='Neo', last_name='',
                            username='neo', is_bot=False)
    assert await wm.maybe_send_private_welcome(db, FakeBot(), other) is False
    doc = await db.collection('users').find_one({'_id': 777001})
    assert not doc or not doc.get('private_welcome_at')

    # Enabled: first call sends once, second call is claimed already.
    await db.set_setting('private_welcome',
                         {'enabled': True, 'text': 'Welcome {first_name}!',
                          'media': None})
    bot2 = FakeBot()
    assert await wm.maybe_send_private_welcome(db, bot2, other) is True
    assert await wm.maybe_send_private_welcome(db, bot2, other) is False
    assert len(bot2.sent) == 1 and bot2.sent[0][1] == 'Welcome Neo!'


async def test_group_welcome_handler_button_dedupe_and_disabled(monkeypatch, db):
    '''New-member join sends the per-group welcome with the private-chat
    button; duplicate joins and disabled groups stay silent.'''
    from types import SimpleNamespace

    import sirchatalot.tg.handlers as handlers
    groups = GroupStore(db)
    services = SimpleNamespace(groups=groups, db=db)
    monkeypatch.setattr(handlers, 'get_services', lambda context: services)
    sent = []

    class FakeBot:
        id = 999
        username = 'Jazzudi_bot'

        async def send_message(self, chat_id, text=None, **kwargs):
            sent.append((chat_id, text, kwargs))

        async def get_member_count(self, chat_id):
            return 42

    async def join_update(user_id, first='Nia'):
        return SimpleNamespace(
            effective_chat=SimpleNamespace(
                id=-100555, title='Test Group', type='supergroup'),
            chat_member=SimpleNamespace(
                old_chat_member=SimpleNamespace(status='left'),
                new_chat_member=SimpleNamespace(
                    status='member',
                    user=SimpleNamespace(
                        id=user_id, first_name=first, last_name='Patel',
                        username='nia', is_bot=False))),
            my_chat_member=None)

    context = SimpleNamespace(bot=FakeBot())
    await db.collection('group_welcomes').update_one(
        {'_id': '-100555'},
        {'$set': {'_id': '-100555', 'enabled': True,
                  'text': 'Welcome {mention} to {group_name}! Members: {member_count}',
                  'button_label': 'Jazmin se baat kro 💬', 'media': None}},
        upsert=True)
    await handlers.chat_member(await join_update(3131), context)
    assert len(sent) == 1
    chat_id, text, kwargs = sent[0]
    assert chat_id == -100555 and 'Test Group' in text and '42' in text
    assert kwargs.get('parse_mode') == 'HTML'
    button = kwargs['reply_markup'].inline_keyboard[0][0]
    assert button.text == 'Jazmin se baat kro 💬'
    assert button.url == 'https://t.me/Jazzudi_bot?start=welcome_100555'

    # Duplicate delivery of the same join: no second welcome.
    await handlers.chat_member(await join_update(3131), context)
    assert len(sent) == 1

    # Disabled for this group: silent even for a different new member.
    await db.collection('group_welcomes').update_one(
        {'_id': '-100555'}, {'$set': {'enabled': False}})
    await handlers.chat_member(await join_update(3132, 'Ravi'), context)
    assert len(sent) == 1


async def test_group_welcome_hardened_paths(db, monkeypatch):
    '''Hardened join paths: restricted-outsiders joining count as joins,
    restricted-insiders (unmute) do not, the new_chat_members service
    message welcomes too, a failing ensure_group never blocks the
    welcome, and a failed send clears dedupe so the sibling path retries.'''
    from types import SimpleNamespace

    import sirchatalot.tg.handlers as handlers
    import sirchatalot.welcome as welcome_mod
    CHAT = -100777
    groups = GroupStore(db)
    services = SimpleNamespace(groups=groups, db=db)
    monkeypatch.setattr(handlers, 'get_services', lambda context: services)
    await db.collection('group_welcomes').update_one(
        {'_id': str(CHAT)},
        {'$set': {'_id': str(CHAT), 'enabled': True,
                  'text': 'Welcome {mention} to {group_name}!',
                  'button_label': 'Jazmin se baat kro 💬', 'media': None}},
        upsert=True)

    def mk_user(uid, first='Nia'):
        return SimpleNamespace(id=uid, first_name=first, last_name='P',
                               username='u%d' % uid, is_bot=False)

    class FakeBot:
        id = 999
        username = 'Jazzudi_bot'
        fail = False

        def __init__(self):
            self.sent = []

        async def send_message(self, chat_id, text=None, **kwargs):
            if self.fail:
                raise RuntimeError('network down')
            self.sent.append((chat_id, text, kwargs))

        async def get_member_count(self, chat_id):
            return 7

    def join_update(user, old='left', old_is_member=None):
        old_cm = SimpleNamespace(status=old)
        if old_is_member is not None:
            old_cm.is_member = old_is_member
        return SimpleNamespace(
            effective_chat=SimpleNamespace(
                id=CHAT, title='T Group', type='supergroup'),
            chat_member=SimpleNamespace(
                old_chat_member=old_cm,
                new_chat_member=SimpleNamespace(status='member', user=user)),
            my_chat_member=None)

    context = SimpleNamespace(bot=FakeBot())

    # restricted outsider (is_member False) -> member IS a join.
    await handlers.chat_member(
        join_update(mk_user(4141), old='restricted', old_is_member=False), context)
    assert len(context.bot.sent) == 1

    # restricted insider (is_member True) unmuted -> NOT a join, silent.
    await handlers.chat_member(
        join_update(mk_user(4242), old='restricted', old_is_member=True), context)
    assert len(context.bot.sent) == 1

    # Service-message path welcomes a freshly added member.
    svc_update = SimpleNamespace(
        effective_chat=SimpleNamespace(
            id=CHAT, title='T Group', type='supergroup'),
        effective_message=SimpleNamespace(new_chat_members=[mk_user(4343)]))
    await handlers.group_new_members(svc_update, context)
    assert len(context.bot.sent) == 2

    # ensure_group exploding (DB hiccup) must not block the welcome.
    async def boom(*a, **k):
        raise RuntimeError('db down')
    monkeypatch.setattr(groups, 'ensure_group', boom)
    await handlers.chat_member(join_update(mk_user(4444)), context)
    assert len(context.bot.sent) == 3
    monkeypatch.undo()
    monkeypatch.setattr(handlers, 'get_services', lambda context: services)

    # Failed send: dedupe cleared, immediate retry via the other path works.
    welcome_mod.forget_group_join(CHAT, 4545)
    context.bot.fail = True
    await handlers.chat_member(join_update(mk_user(4545)), context)
    assert len(context.bot.sent) == 3
    context.bot.fail = False
    svc2 = SimpleNamespace(
        effective_chat=SimpleNamespace(
            id=CHAT, title='T Group', type='supergroup'),
        effective_message=SimpleNamespace(new_chat_members=[mk_user(4545)]))
    await handlers.group_new_members(svc2, context)
    assert len(context.bot.sent) == 4


async def test_private_welcome_on_start_sends_media_with_caption(db):
    '''/start with configured media: ONE attached message (media +
    caption), no separate text reply; without media, text-only path.'''
    import base64

    from sirchatalot.commands import CommandContext
    center, persona, groups, cfg = make_center(db)
    tiny = base64.b64encode(b'\x89PNG\r\n\x1a\nfake').decode()
    await db.set_setting('private_welcome', {
        'enabled': True, 'text': 'Welcome {first_name}!',
        'media': {'filename': 'w.png', 'content_type': 'image/png',
                  'data': tiny}})
    sent = []

    class FakeBot:
        async def send_photo(self, chat_id, photo=None, caption=None,
                             **kwargs):
            sent.append((chat_id, caption, kwargs))

    ctx = CommandContext(
        actor_id=606060, actor_name='Testy User', username='testy',
        chat_type='private', bot=FakeBot())
    result = await center._private_welcome_on_start(ctx)
    assert result is None  # fully delivered; caller sends nothing else
    assert len(sent) == 1
    assert sent[0][0] == 606060 and sent[0][1] == 'Welcome Testy!'

    # Second /start: welcome is re-sent (explicit action), still as one
    # media+caption message; the stamp only dedupes regular messages.
    assert await center._private_welcome_on_start(ctx) is None
    assert len(sent) == 2
    doc = await db.collection('users').find_one({'_id': 606060})
    assert doc and doc.get('private_welcome_at')

    # No media configured: rendered text is returned, nothing sent.
    sent.clear()
    await db.set_setting('private_welcome', {
        'enabled': True, 'text': 'Hello {first_name}', 'media': None})
    ctx2 = CommandContext(
        actor_id=707070, actor_name='Nia Patel', username='nia',
        chat_type='private', bot=FakeBot())
    assert await center._private_welcome_on_start(ctx2) == 'Hello Nia'
    assert sent == []


async def test_dashboard_welcome_endpoints(api, db):
    '''Private/group welcome config persists, media round-trips, partial
    saves do not clear media, and bad media is rejected.'''
    tiny_png = ('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8'
                'Xw8AAwMCAO+ip1sAAAAASUVORK5CYII=')
    body = await (await api.get('/api/welcome/private')).json()
    assert body['enabled'] is False and body['has_media'] is False

    resp = await api.post('/api/welcome/private', json={
        'enabled': True, 'text': 'Hi {first_name}',
        'media': {'filename': 'w.png', 'content_type': 'image/png',
                  'data': tiny_png}})
    saved = await resp.json()
    assert resp.status == 200 and saved['enabled'] is True
    assert saved['has_media'] is True and saved['media_filename'] == 'w.png'
    media_resp = await api.get('/api/welcome/private/media')
    assert media_resp.status == 200
    assert media_resp.content_type == 'image/png'
    assert (await media_resp.read()).startswith(b'\x89PNG')

    # Partial save without media keeps the saved media.
    resp = await api.post('/api/welcome/private', json={
        'enabled': True, 'text': 'Changed text'})
    assert (await resp.json())['has_media'] is True
    # Explicit clear removes it.
    resp = await api.post('/api/welcome/private', json={
        'enabled': True, 'text': 'Changed text', 'clear_media': True})
    assert (await resp.json())['has_media'] is False

    bad = await api.post('/api/welcome/private', json={
        'enabled': True, 'text': 'x',
        'media': {'filename': 'bad.png', 'data': '!!!not-base64!!!'}})
    assert bad.status == 400

    resp = await api.post('/api/welcome/group', json={
        'chat_id': '-100555', 'enabled': True, 'text': 'Welcome!',
        'button_label': 'Chat now'})
    saved = await resp.json()
    assert saved['button_label'] == 'Chat now' and saved['enabled'] is True
    got = await (await api.get(
        '/api/welcome/group?chat_id=-100555')).json()
    assert got['text'] == 'Welcome!' and got['button_label'] == 'Chat now'
    missing = await api.get('/api/welcome/group')
    assert missing.status == 400


async def test_broadcast_expired_staged_media_fails_clearly(api, db):
    '''A staged-media token that no longer exists (bot restarted / staging
    expired) must fail with one clear message instead of a photo-kind
    broadcast with no media failing cryptically on every target.'''
    resp = await api.post('/api/broadcasts', json={
        'kind': 'photo', 'text': 'hello', 'media_token': 'deadbeefdeadbeef',
        'group_ids': ['-1006067128187']})
    body = await resp.json()
    assert resp.status == 400
    assert 'not found' in body['error']

    from sirchatalot.broadcasts import BroadcastService
    center, persona, groups, cfg = make_center(db)
    svc = BroadcastService(db, groups, center, bot=object())
    result = await svc.send(
        actor_id=999, kind='photo', text='x', group_ids=['-1006067128187'],
        media=None)
    assert result['ok'] is False and 'Media is required' in result['error']


async def test_quick_reply_matching_rotation_and_cooldown(db):
    '''Fuzzy Hinglish matching hits, variants rotate (never the same one
    twice in a row), and the per-user cooldown falls through to AI.'''
    from datetime import datetime, timedelta, timezone

    from sirchatalot import quick_replies as qm
    await db.collection(qm.COLLECTION).insert_one({
        '_id': 'e1', 'triggers': ['what is the price'],
        'variants': ['Price is Rs 999, {first_name}.',
                     'Sure! The price is Rs 999.'],
        'status': 'approved', 'enabled': True, 'priority': 0,
        'usage_count': 0})
    await db.collection(qm.COLLECTION).insert_one({
        '_id': 'e2', 'triggers': ['what is the timing'],
        'variants': ['We open at 9 AM.'], 'status': 'draft',
        'enabled': True, 'priority': 0, 'usage_count': 0})
    assert qm.score_match('What is the price?', ['what is the price']) == 100
    assert qm.score_match('bhai price kya hai', ['what is the price']) >= 60
    assert qm.score_match('random cricket score', ['what is the price']) < 60

    first = await qm.match_reply(db, 'bhai price kya hai', user_id=111)
    assert first in ('Price is Rs 999, dost.', 'Sure! The price is Rs 999.')
    # Cooldown: same user again within the window -> AI takes over.
    assert await qm.match_reply(db, 'what is the price', user_id=111) is None
    # Draft entries never match.
    assert await qm.match_reply(db, 'what is the timing', user_id=222) is None
    # Rotation: clear cooldown, next pick must differ from the last used.
    usage = await db.collection(qm.USAGE_COLLECTION).find_one(
        {'_id': 'e1:111'})
    await db.collection(qm.USAGE_COLLECTION).update_one(
        {'_id': 'e1:111'},
        {'$set': {'last_used_at': datetime.now(timezone.utc)
                  - timedelta(hours=1)}})
    second = await qm.match_reply(db, 'what is the price', user_id=111)
    assert second is not None and second != first


async def test_quick_reply_process_text_instant_path(db):
    '''A matching question answers instantly from the approved entry —
    the LLM script is only consumed after the cooldown kicks in.'''
    from sirchatalot import quick_replies as qm
    from tests.test_agent import text_result
    await db.collection(qm.COLLECTION).insert_one({
        '_id': 'e1', 'triggers': ['price kya hai'],
        'variants': ['Price sirf Rs 999 hai.'], 'status': 'approved',
        'enabled': True, 'priority': 0, 'usage_count': 0})
    manager, registry = make_manager(
        db, [text_result('LLM ANSWER')], persona=PersonaStore(db))
    outcome = await manager.process_text(424242, 'bhai price kya hai?')
    assert outcome.text == 'Price sirf Rs 999 hai.'
    # Cooldown: same question again falls through to the LLM.
    outcome2 = await manager.process_text(424242, 'price kya hai?')
    assert outcome2.text == 'LLM ANSWER'
    # RAG-grounded turns still get the approved instant answer.
    outcome3 = await manager.process_text(
        515151, 'price kya hai?', rag_grounded=True)
    assert outcome3.text == 'Price sirf Rs 999 hai.'

    # Everywhere: Bot Behaviour OFF still fires quick replies (they are
    # curated content, not persona prompt), and retry rotates through
    # the same instant path once the cooldown has passed.
    from datetime import datetime, timedelta, timezone
    manager2, _ = make_manager(
        db, [text_result('LLM2')], persona=PersonaStore(db))
    off = await manager2.process_text(
        626262, 'price kya hai?', behaviour_enabled=False)
    assert off.text == 'Price sirf Rs 999 hai.'
    retried = await manager2.retry(626262)
    assert retried.text == 'LLM2'  # cooldown -> fresh AI answer
    await db.collection(qm.USAGE_COLLECTION).update_one(
        {'_id': 'e1:626262'},
        {'$set': {'last_used_at': datetime.now(timezone.utc)
                  - timedelta(hours=1)}})
    retried2 = await manager2.retry(626262)
    assert retried2.text == 'Price sirf Rs 999 hai.'


async def test_quick_reply_suggestions_from_history(db):
    '''Frequent questions in history become draft suggestions seeded from
    the actual past answers; re-running does not duplicate them.'''
    from sirchatalot import quick_replies as qm
    msgs = []
    for _ in range(2):
        msgs += [{'role': 'user', 'content': 'What is the price?'},
                 {'role': 'assistant', 'content': 'The price is Rs 999.'}]
    msgs += [{'role': 'user', 'content': 'what is the price please'},
             {'role': 'assistant', 'content': 'Rs 999 only, sir.'}]
    await db.collection('chat_history').insert_one(
        {'_id': 555, 'messages': msgs})
    created = await qm.suggest_from_history(db)
    assert len(created) == 1
    draft = created[0]
    assert draft['status'] == 'draft' and draft['source_count'] >= 3
    assert any('price' in t.casefold() for t in draft['triggers'])
    assert 'The price is Rs 999.' in draft['variants']
    assert await qm.suggest_from_history(db) == []


async def test_dashboard_quick_reply_endpoints(api, db):
    '''Create/list/approve/toggle/update/delete round-trip via the API.'''
    bad = await api.post('/api/quick-replies', json={
        'triggers': ['price?'], 'variants': []})
    assert bad.status == 400

    resp = await api.post('/api/quick-replies', json={
        'triggers': ['price kya hai'], 'variants': ['Rs 999 hai.'],
        'category': 'pricing', 'status': 'draft'})
    created = await resp.json()
    assert resp.status == 200 and created['reply']['status'] == 'draft'
    rid = created['reply']['id']

    listing = await (await api.get('/api/quick-replies')).json()
    assert [r['id'] for r in listing['replies']] == [rid]

    approved = await (await api.post(
        f'/api/quick-replies/{rid}/approve', json={})).json()
    assert approved['reply']['status'] == 'approved'
    assert approved['reply']['enabled'] is True

    toggled = await (await api.post(
        f'/api/quick-replies/{rid}/toggle', json={'enabled': False})).json()
    assert toggled['reply']['enabled'] is False

    updated = await (await api.post(f'/api/quick-replies/{rid}', json={
        'variants': ['Rs 999 hai, {first_name}!', 'Bilkul Rs 999.']})).json()
    assert updated['reply']['variants'] == ['Rs 999 hai, {first_name}!',
                                            'Bilkul Rs 999.']
    assert updated['reply']['category'] == 'pricing'

    deleted = await api.delete(f'/api/quick-replies/{rid}')
    assert deleted.status == 200
    listing = await (await api.get('/api/quick-replies')).json()
    assert listing['replies'] == []


def test_group_mode_all_except_admins():
    '''New reply mode: everyone gets a response except group admins;
    normalize accepts the mode and other modes are unchanged.'''
    from sirchatalot.groups import GroupStore, normalize_settings
    assert normalize_settings(
        {'group_mode': 'all_except_admins'})['group_mode'] == \
        'all_except_admins'
    should = GroupStore.should_reply
    exc = {'group_mode': 'all_except_admins'}
    assert should('hello everyone', exc, is_admin=False) is True
    assert should('hello everyone', exc, is_admin=True) is False
    assert should('hello everyone', {'group_mode': 'all'},
                  is_admin=True) is True
    assert should('hello everyone', {'group_mode': 'mentions'},
                  is_admin=True) is False
    assert should('@bot hello', {'group_mode': 'mentions'},
                  is_admin=True, mentioned=True) is True
    # all_except_admins is strict: even a mention from an admin gets no reply
    assert should('@bot hello', exc, is_admin=True, mentioned=True) is False
    assert should('hello', exc, is_admin=False, mentioned=True) is True


async def test_group_rag_grounding_uses_group_owner(db):
    '''Group turns retrieve RAG chunks as owner 'group:<id>' so only this
    group's knowledge (+ common) is searched.'''
    from types import SimpleNamespace

    from sirchatalot.persona import PersonaStore
    from tests.test_agent import text_result
    calls = []

    class StubRag:
        async def semantic_search(self, text, user_id=None, n_results=None,
                                  **kwargs):
            calls.append(user_id)
            return [SimpleNamespace(document='Group fact 42',
                                    filename='transcript.txt',
                                    distance=0.1)]

    manager, _reg = make_manager(
        db, [text_result('grounded answer')], persona=PersonaStore(db))
    manager.files_rag = StubRag()
    outcome = await manager.process_text(
        111, 'what is the group fact?', scope='group:-100999',
        rag_grounded=True)
    assert outcome.text == 'grounded answer'
    assert calls and all(c == 'group:-100999' for c in calls)


async def test_group_transcript_capture_flushes_to_rag_index(db):
    '''Group messages buffer per group and flush into a RAG-indexed
    transcript doc owned by that group.'''
    from types import SimpleNamespace

    import sirchatalot.tg.handlers as handlers
    processed = []

    class StubRag:
        async def process_text(self, text, user_id=None, filename=None):
            processed.append((user_id, filename, text))
            return True

    services = SimpleNamespace(db=db, files_rag=StubRag())
    chat = SimpleNamespace(id=-100777)
    sender = SimpleNamespace(id=3131, first_name='Asha', username='asha')
    for i in range(20):
        await handlers._capture_group_message(
            services, chat, sender, f'hello {i}')
    assert len(processed) == 1
    owner, filename, text = processed[0]
    assert owner == 'group:-100777' and filename == 'transcript.txt'
    assert 'Asha: hello 0' in text and 'Asha: hello 19' in text
    blob = await db.get_document('group:-100777', 'transcript.txt')
    assert blob and b'hello 19' in blob


async def test_group_system_prompt_applies_in_group_scope(db):
    '''The storage scope 'group:<id>' must be treated as the group chat
    by prompt_block: group system prompt and reply-mode behaviour lines
    reach the prompt (previously they silently dropped out).'''
    persona = PersonaStore(db)
    await persona.save_persona({
        'master_prompt': 'You are Jazmin, a friendly virtual agent.',
        'system_prompts': {'group': 'GROUPMARKER stay on topic here.',
                           'private': ''},
        'language': 'English'})
    await persona.save_behaviour({'reply_mode': 'mentions'})
    block = await persona.prompt_block(
        scope='group:-100999', group={'group_mode': 'mentions'})
    assert 'You are Jazmin' in block
    assert 'GROUPMARKER stay on topic here.' in block
    assert 'Reply mode: mentions' in block


async def test_current_prompt_reaches_model_in_group_and_private_turns(db):
    '''The current (configured) prompt is actually implemented end to
    end: the system message handed to the engine carries the master
    prompt in both group and private turns, with group-only
    instructions scoped to group turns.'''
    from tests.test_agent import text_result

    persona = PersonaStore(db)
    await persona.save_persona({
        'name': 'Jazmin',
        'master_prompt': 'You are Jazmin, a friendly virtual agent.',
        'system_prompts': {'group': 'GROUPMARKER only in groups.',
                           'private': ''}})
    manager, registry = make_manager(
        db, [text_result('group hi'), text_result('private hi')],
        persona=persona)
    await manager.process_text(
        4242, 'Describe your bot once', scope='group:-100999',
        history_id=-100999, group={'group_mode': 'mentions'})
    group_system = registry.engines['primary'].calls[0]['messages'][0]['content']
    assert 'You are Jazmin, a friendly virtual agent.' in group_system
    assert 'GROUPMARKER only in groups.' in group_system
    await manager.process_text(4242, 'Describe your bot once')
    private_system = registry.engines['primary'].calls[1]['messages'][0]['content']
    assert 'You are Jazmin, a friendly virtual agent.' in private_system
    assert 'GROUPMARKER' not in private_system


async def test_admin_group_message_flushes_immediately_and_persists(db):
    '''An admin's group message is flushed to knowledge right away (not
    left in the RAM buffer until 20 messages / 5 minutes) and kept in
    the long-lived admin-statements doc, outside the rolling
    transcript window. Regular messages stay out of that doc.'''
    from types import SimpleNamespace

    import sirchatalot.tg.handlers as handlers
    processed = []

    class StubRag:
        async def process_text(self, text, user_id=None, filename=None):
            processed.append((user_id, filename, text))
            return True

    services = SimpleNamespace(db=db, files_rag=StubRag())
    chat = SimpleNamespace(id=-100888)
    admin_sender = SimpleNamespace(id=9999, first_name='Boss',
                                   username='boss')
    await handlers._capture_group_message(
        services, chat, admin_sender, 'only admins post links here',
        admin=True)
    assert any(fn == 'admin-statements.txt' for _, fn, _ in processed)
    blob = await db.get_document('group:-100888', 'admin-statements.txt')
    assert blob and b'only admins post links here' in blob
    regular = SimpleNamespace(id=3131, first_name='Asha', username='asha')
    await handlers._capture_group_message(
        services, chat, regular, 'assalamualaikum everyone')
    blob = await db.get_document('group:-100888', 'admin-statements.txt')
    assert b'assalamualaikum' not in blob


async def test_group_knowledge_injected_in_normal_group_turn(db):
    '''Ordinary group turns (not just all_except_admins grounded ones)
    retrieve this group's recorded statements as background context,
    and the injection is suppressed when RAG is off for the user.'''
    from types import SimpleNamespace

    from tests.test_agent import text_result

    class StubRag:
        async def semantic_search(self, text, user_id=None, n_results=None,
                                  **kwargs):
            assert user_id == 'group:-100999'
            return [SimpleNamespace(
                document='Boss: meetings start at 9pm sharp',
                filename='admin-statements.txt', distance=0.1)]

    await db.upsert_file('group:-100999', 'admin-statements.txt',
                         'Admin statements', True)
    manager, registry = make_manager(
        db, [text_result('meetings at 9'), text_result('plain')],
        persona=PersonaStore(db))
    manager.files_rag = StubRag()
    await manager.process_text(
        111, 'when does the meeting start?', scope='group:-100999',
        history_id=-100999, group={'group_mode': 'mentions'})
    system = registry.engines['primary'].calls[0]['messages'][0]['content']
    assert 'Group knowledge recorded in this group' in system
    assert 'meetings start at 9pm sharp' in system
    await manager.process_text(
        111, 'when does the meeting start?', scope='group:-100999',
        history_id=-100999, group={'group_mode': 'mentions'},
        disabled_tools={'semantic_search'})
    system = registry.engines['primary'].calls[1]['messages'][0]['content']
    assert 'Group knowledge recorded' not in system


async def test_users_list_includes_group_member_ids(api, db):
    '''Everyone the bot has seen — including group-only members who never
    opened a private chat — appears in the Audience users list.'''
    await db.collection('groups').insert_one({
        '_id': '-100999000', 'chat_id': '-100999000', 'title': 'T',
        'status': 'active', 'settings': {}, 'owner_ids': [],
        'member_ids': [555001, 555002]})
    users = await (await api.get('/api/users')).json()
    ids = {u['id'] for u in users['users']}
    assert '555001' in ids and '555002' in ids
    by_id = {u['id']: u for u in users['users']}
    assert by_id['555001']['name'] == 'User 555001'
    # Group-only members are flagged can_dm=False until they open a
    # private chat (private history), after which DM becomes possible.
    assert by_id['555001']['can_dm'] is False
    await db.save_history(555001, [{'role': 'user', 'content': 'hi'}])
    users = await (await api.get('/api/users')).json()
    by_id = {u['id']: u for u in users['users']}
    assert by_id['555001']['can_dm'] is True


async def test_broadcast_media_token_survives_failed_send(db):
    '''Staged media token is only consumed after a successful send, so a
    failed broadcast (e.g. network down) can be retried as-is.'''
    import time as _time

    from sirchatalot.dashboard import DashboardServer
    cfg = make_config(telegram={'token': 't', 'admin_id': 999})
    application = FakeApplication()
    server = DashboardServer(db, cfg, application)
    await GroupStore(db).register('-100999000', title='T', verified=True)
    token = 'tok123'
    server._broadcast_media[token] = {
        'data': b'PNGDATA', 'filename': 'x.png',
        'content_type': 'image/png', 'kind': 'photo', 'ts': _time.monotonic()}
    bot = application.bot
    original = bot.send_photo

    async def failing(**kwargs):
        raise RuntimeError('network down')

    bot.send_photo = failing
    async with TestClient(TestServer(server._app())) as http:
        resp = await http.post('/api/broadcasts', json={
            'kind': 'photo', 'text': 'hi', 'media_token': token,
            'group_ids': ['-100999000'], 'audience': 'groups'})
        body = await resp.json()
        assert body['failed'] == 1 and body['sent'] == 0
        assert token in server._broadcast_media  # retained for retry

        # Partial delivery (1 sent / 1 failed): token still retained so
        # the failed target can be resent with the same attachment.
        await GroupStore(db).register('-100999001', title='B', verified=True)

        async def selective(chat_id=None, **kwargs):
            if str(chat_id) == '-100999000':
                raise RuntimeError('down for A')
            return await original(**kwargs)

        bot.send_photo = selective
        resp = await http.post('/api/broadcasts', json={
            'kind': 'photo', 'text': 'hi', 'media_token': token,
            'group_ids': ['-100999000', '-100999001'], 'audience': 'groups'})
        body = await resp.json()
        assert body['sent'] == 1 and body['failed'] == 1
        assert token in server._broadcast_media

        bot.send_photo = original
        resp = await http.post('/api/broadcasts', json={
            'kind': 'photo', 'text': 'hi', 'media_token': token,
            'group_ids': ['-100999000'], 'audience': 'groups'})
        body = await resp.json()
        assert body['sent'] == 1
        assert token not in server._broadcast_media  # consumed on success


async def test_send_with_retry_network_backoff(monkeypatch):
    '''Transient NetworkError retries with backoff; TimedOut retries
    exactly once (group photo sends were intermittently lost), then
    propagates.'''
    import sirchatalot.broadcasts as bc
    from telegram.error import NetworkError, TimedOut
    delays = []

    async def fake_sleep(seconds):
        delays.append(seconds)

    monkeypatch.setattr(bc.asyncio, 'sleep', fake_sleep)
    center_svc = bc.BroadcastService.__new__(bc.BroadcastService)
    attempts = {'n': 0}

    async def flaky(**kwargs):
        attempts['n'] += 1
        if attempts['n'] < 3:
            raise NetworkError('dns failed')
        return 'sent-ok'

    assert await center_svc._send_with_retry(flaky, {}) == 'sent-ok'
    assert attempts['n'] == 3 and delays == [2, 5]

    attempts['n'] = 0

    async def slow(**kwargs):
        attempts['n'] += 1
        raise TimedOut('too slow')

    try:
        await center_svc._send_with_retry(slow, {})
        raise AssertionError('TimedOut must propagate')
    except TimedOut:
        pass
    assert attempts['n'] == 2  # initial attempt + one timeout retry
    assert delays == [2, 5, 2]

    # A timeout that clears on the retry delivers normally.
    attempts['n'] = 0
    delays.clear()

    async def slow_then_ok(**kwargs):
        attempts['n'] += 1
        if attempts['n'] == 1:
            raise TimedOut('too slow once')
        return 'sent-after-retry'

    assert await center_svc._send_with_retry(slow_then_ok, {}) == \
        'sent-after-retry'
    assert attempts['n'] == 2 and delays == [2]


async def test_broadcast_jitter_between_targets(db, monkeypatch):
    '''Broadcast pacing is fast now: group sends keep only a tiny jitter
    (fractions of a second, not seconds) and user sends run concurrently
    instead of sleeping one-by-one between every target.'''
    from types import SimpleNamespace

    import sirchatalot.broadcasts as bc
    delays = []

    async def fake_sleep(seconds):
        delays.append(seconds)

    monkeypatch.setattr(bc.asyncio, 'sleep', fake_sleep)
    center, persona, groups, cfg = make_center(db)
    await groups.register('-100999000', title='T', verified=True)
    await groups.register('-100999001', title='T2', verified=True)
    await db.set_user_identity(777001, 'One', 'one', private=True)
    await db.set_user_identity(777002, 'Two', 'two', private=True)
    sent = []

    class FakeBot:
        async def send_message(self, chat_id=None, text=None, **kwargs):
            sent.append(chat_id)
            return SimpleNamespace(message_id=1)

    svc = bc.BroadcastService(db, groups, center, FakeBot())
    result = await svc.send(
        actor_id=999, kind='text', text='hi',
        group_ids=['-100999000', '-100999001'],
        user_ids=[777001, 777002], audience='all')
    assert result['sent'] == 4 and result['failed'] == 0
    assert sent == [-100999000, -100999001, 777001, 777002]
    # Only the two sequential group sends are paced, briefly.
    assert len(delays) == 1
    assert all(bc.BROADCAST_JITTER_MIN_SECONDS <= d
               <= bc.BROADCAST_JITTER_MAX_SECONDS for d in delays)
    assert bc.BROADCAST_JITTER_MAX_SECONDS <= 0.25
    assert bc.BROADCAST_CONCURRENCY >= 4


async def test_broadcast_users_send_concurrently(db):
    '''User recipients overlap in flight (bounded by the semaphore)
    instead of waiting for each send + jitter to finish in sequence.'''
    import asyncio as _asyncio
    from types import SimpleNamespace

    import sirchatalot.broadcasts as bc

    center, persona, groups, cfg = make_center(db)
    active = 0
    peak = 0
    sent = []

    class FakeBot:
        async def send_message(self, chat_id=None, text=None, **kwargs):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await _asyncio.sleep(0.02)
            active -= 1
            sent.append(chat_id)
            return SimpleNamespace(message_id=1)

    svc = bc.BroadcastService(db, groups, center, FakeBot())
    user_ids = [880000 + i for i in range(12)]
    for uid in user_ids:
        await db.set_user_identity(uid, f'U{uid}', f'u{uid}', private=True)
    result = await svc.send(
        actor_id=999, kind='text', text='hi',
        user_ids=user_ids, audience='users')
    assert result['sent'] == 12 and result['failed'] == 0
    assert sorted(sent) == sorted(user_ids)
    assert 1 < peak <= bc.BROADCAST_CONCURRENCY


async def test_broadcast_progress_callback(db, monkeypatch):
    '''on_progress fires after every target with cumulative counts and a
    total known upfront (drives the Send-button progress bar).'''
    from types import SimpleNamespace

    import sirchatalot.broadcasts as bc

    async def _sleep_noop(seconds):
        return None

    monkeypatch.setattr(bc.asyncio, 'sleep', _sleep_noop)
    center, persona, groups, cfg = make_center(db)
    await groups.register('-100999000', title='T', verified=True)
    await db.set_user_identity(777001, 'One', 'one', private=True)

    class FakeBot:
        async def send_message(self, chat_id=None, text=None, **kwargs):
            return SimpleNamespace(message_id=1)

    events = []

    async def on_progress(payload):
        events.append(payload)

    svc = bc.BroadcastService(db, groups, center, FakeBot())
    result = await svc.send(
        actor_id=999, kind='text', text='hi',
        group_ids=['-100999000'], user_ids=[777001], audience='all',
        on_progress=on_progress)
    assert result['sent'] == 2 and result['failed'] == 0
    assert [e['done'] for e in events] == [1, 2]
    assert [e['total'] for e in events] == [2, 2]
    assert [e['sent'] for e in events] == [1, 2]
    assert events[-1]['ok'] is True


async def test_broadcast_stream_endpoint(api):
    '''POST /api/broadcasts/stream emits NDJSON progress lines followed
    by the final result; validation errors stay plain JSON.'''
    import json as _json
    await api.post('/api/groups', json={'chat_id': '-100', 'title': 'A'})
    resp = await api.post('/api/broadcasts/stream', json={
        'actor_id': 999, 'kind': 'text', 'text': 'Hello groups',
        'group_ids': ['-100']})
    assert resp.status == 200
    lines = [ln for ln in (await resp.text()).splitlines() if ln.strip()]
    events = [_json.loads(ln) for ln in lines]
    assert events[0]['type'] == 'progress'
    assert events[0]['done'] == 1 and events[0]['total'] == 1
    assert events[-1]['type'] == 'result'
    assert events[-1]['result']['sent'] == 1
    assert events[-1]['result']['failed'] == 0

    bad = await api.post('/api/broadcasts/stream', json={
        'kind': 'photo', 'text': 'x', 'media_token': 'deadbeefdeadbeef',
        'group_ids': ['-100']})
    assert bad.status == 400
    assert 'not found' in (await bad.json())['error']


def test_broadcast_sidebar_section_present():
    '''Broadcast is its own sidebar section reusing the studio composer
    (no stale alias redirecting #broadcast to the studio).'''
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    for marker in ('data-nav="broadcast"', 'render:renderBroadcast',
                   'async function renderBroadcast', 'bc-page',
                   "querySelector('#bcOverlay .bc-modal')"):
        assert marker in html, marker
    assert "broadcast:'studio'" not in html
    # No recipient is pre-selected in the composer any more.
    assert '_seeded' not in html
    assert 'bc.groups.add(String(g.chat_id))' not in html
    # The whole composer form survives a page refresh (localStorage).
    for marker in ('BC_FORM_KEY', 'saveBcForm', 'loadBcForm',
                   'applyBcFormDom', '_bcFormLoaded',
                   'if(!num(r.failed))',
                   'postBroadcastStream', 'setBcProgress',
                   'bc-progress-fill', '/api/broadcasts/stream',
                   'bc-resend-failed', 'Resend to', 'bcErrorLabel',
                   'performBroadcast'):
        assert marker in html, marker


async def test_group_tag_user_endpoint(api, db):
    '''Tagging a member sends one group message mentioning them with a
    "Bot start karo" deep-link button; bad input fails cleanly.'''
    await api.post('/api/groups', json={'chat_id': '-100999000', 'title': 'T'})
    await db.set_user_identity(3131, 'Nia Patel', 'nia')
    api.fake_bot.username = 'Jazzudi_bot'
    resp = await api.post('/api/groups/-100999000/tag-user', json={
        'user_id': '3131', 'text': 'Hi {first_name}, bot start karo!'})
    assert resp.status == 200
    calls = [kw for kind, kw in api.moderation_calls if kind == 'send_message']
    assert calls and calls[-1]['chat_id'] == -100999000
    assert 'Nia' in calls[-1]['text']
    # Tag-in-group always renders in HTML link mode (mention by id), so
    # members without a username still get pinged.
    assert calls[-1]['parse_mode'] == 'HTML'
    button = calls[-1]['reply_markup'].inline_keyboard[0][0]
    assert button.text == 'Bot start karo 💬'
    assert button.url == 'https://t.me/Jazzudi_bot?start=dm_3131'

    bad = await api.post('/api/groups/-100999000/tag-user', json={
        'user_id': '3131', 'text': ''})
    assert bad.status == 400
    missing = await api.post('/api/groups/-100888000/tag-user', json={
        'user_id': '3131', 'text': 'hello'})
    assert missing.status == 404


async def test_group_tag_all_endpoint(api, db):
    '''Tag-all sends ONE message mentioning every known member (bot itself
    excluded) with the card's inline button; without {mention} the
    mentions are prefixed; bad input fails cleanly.'''
    await api.post('/api/groups', json={'chat_id': '-100999111', 'title': 'TagAll Group'})
    await db.set_user_identity(5151, 'Nia Patel', 'nia')
    await db.set_user_identity(5252, 'Ravi Kumar', 'ravi')
    await db.collection('groups').update_one(
        {'_id': '-100999111'},
        {'$set': {'member_ids': [5151, 5252, 999, 5151]}})
    api.fake_bot.username = 'Jazzudi_bot'
    api.fake_bot.id = 999
    resp = await api.post('/api/groups/-100999111/tag-all', json={
        'text': 'Welcome {mention} to {group_name}! Members: {member_count}',
        'button_label': 'Jazmin se baat kro 💬'})
    assert resp.status == 200
    body = await resp.json()
    assert body['tagged'] == 2 and body['messages'] == 1
    calls = [kw for kind, kw in api.moderation_calls if kind == 'send_message']
    assert calls and calls[-1]['chat_id'] == -100999111
    text = calls[-1]['text']
    assert '<a href="tg://user?id=5151">Nia Patel</a>' in text
    assert '<a href="tg://user?id=5252">Ravi Kumar</a>' in text
    assert 'TagAll Group' in text and 'Members: 2' in text
    assert calls[-1]['parse_mode'] == 'HTML'
    button = calls[-1]['reply_markup'].inline_keyboard[0][0]
    assert button.text == 'Jazmin se baat kro 💬'
    assert button.url == 'https://t.me/Jazzudi_bot?start=welcome_100999111'

    # No {mention} in template: mentions are STILL prefixed as tg://
    # id-links in HTML mode — plain @username/bare-name text never pings
    # members without usernames, so it is never sent any more. A member
    # with no username (5353) is linked by id with their name as label.
    await db.set_user_identity(5353, 'NoUser Name', '')
    await db.collection('groups').update_one(
        {'_id': '-100999111'},
        {'$set': {'member_ids': [5151, 5252, 5353, 999]}})
    resp2 = await api.post('/api/groups/-100999111/tag-all', json={
        'text': 'Hello sabko!', 'button_label': 'Start karo'})
    assert resp2.status == 200
    body2 = await resp2.json()
    assert body2['tagged'] == 3
    calls = [kw for kind, kw in api.moderation_calls if kind == 'send_message']
    plain_text = calls[-1]['text']
    assert plain_text.startswith('<a href="tg://user?id=5151">Nia Patel</a>')
    assert '<a href="tg://user?id=5353">NoUser Name</a>' in plain_text
    assert 'Hello sabko!' in plain_text
    assert calls[-1]['parse_mode'] == 'HTML'

    bad = await api.post('/api/groups/-100999111/tag-all', json={'text': ''})
    assert bad.status == 400
    missing = await api.post('/api/groups/-100888111/tag-all', json={
        'text': 'hello'})
    assert missing.status == 404
    await api.post('/api/groups', json={'chat_id': '-100999222', 'title': 'Empty'})
    empty = await api.post('/api/groups/-100999222/tag-all', json={
        'text': 'hello {mention}'})
    assert empty.status == 400


async def test_group_tag_all_chunks_large_groups(api, db):
    '''200 members cannot fit Telegram's 4096-char message limit, so
    tag-all splits into multiple templated messages (each <=4096, each
    with the button) and still tags everyone exactly once.'''
    await api.post('/api/groups', json={'chat_id': '-100999333', 'title': 'Big'})
    ids = list(range(2000001, 2000201))
    await db.collection('groups').update_one(
        {'_id': '-100999333'}, {'$set': {'member_ids': ids}})
    api.fake_bot.username = 'Jazzudi_bot'
    resp = await api.post('/api/groups/-100999333/tag-all', json={
        'text': 'Welcome {mention} to {group_name}!',
        'button_label': 'Jazmin se baat kro 💬'})
    assert resp.status == 200
    body = await resp.json()
    assert body['tagged'] == 200 and body['messages'] > 1
    calls = [kw for kind, kw in api.moderation_calls if kind == 'send_message']
    assert len(calls) == body['messages']
    assert all(len(kw['text']) <= 4096 for kw in calls)
    assert sum(kw['text'].count('tg://user?id=') for kw in calls) == 200
    for kw in calls:
        button = kw['reply_markup'].inline_keyboard[0][0]
        assert button.url == 'https://t.me/Jazzudi_bot?start=welcome_100999333'


async def test_mtproto_settings_and_group_sync(api, db, monkeypatch):
    '''MTProto credentials save partially and the hash is never returned;
    sync merges the full participant list (bots excluded, identities
    recorded) and unconfigured sync fails with a clear message.'''
    from sirchatalot.dashboard import DashboardServer
    saved = await api.post('/api/settings/mtproto', json={
        'api_id': '12345', 'api_hash': 'topsecret'})
    assert saved.status == 200
    body = await saved.json()
    assert body['api_id'] == '12345' and body['api_hash_configured'] is True
    assert 'topsecret' not in str(body)
    got = await (await api.get('/api/settings/mtproto')).json()
    assert got['api_hash_configured'] is True and 'topsecret' not in str(got)
    # Partial save without a hash keeps the saved one.
    await api.post('/api/settings/mtproto', json={'api_id': '999'})
    got = await (await api.get('/api/settings/mtproto')).json()
    assert got['api_id'] == '999' and got['api_hash_configured'] is True

    async def fake_participants(self, chat_id, api_id, api_hash, bot_token):
        assert api_hash == 'topsecret'
        return [
            {'id': 111, 'first_name': 'Old', 'last_name': 'Member',
             'username': 'old', 'is_bot': False},
            {'id': 222, 'first_name': 'New', 'last_name': 'Person',
             'username': 'newp', 'is_bot': False},
            {'id': 999, 'first_name': 'Jazzmin', 'last_name': '',
             'username': 'Jazzudi_bot', 'is_bot': True},
        ]
    monkeypatch.setattr(DashboardServer, '_mtproto_participants',
                        fake_participants)
    await api.post('/api/groups', json={'chat_id': '-100777111', 'title': 'Sync Group'})
    await db.collection('groups').update_one(
        {'_id': '-100777111'}, {'$set': {'member_ids': [111]}})
    resp = await api.post('/api/groups/-100777111/sync-members', json={})
    assert resp.status == 200
    body = await resp.json()
    assert body['synced'] == 2 and body['added'] == 1 and body['known'] == 2
    grp = await db.collection('groups').find_one({'_id': '-100777111'})
    assert set(grp['member_ids']) == {111, 222}
    prof = await db.collection('users').find_one({'_id': 222})
    assert prof and 'New Person' in prof.get('full_name', '')

    await db.set_meta('mtproto_api_id', '')
    await db.set_meta('mtproto_api_hash', '')
    bad = await api.post('/api/groups/-100777111/sync-members', json={})
    assert bad.status == 400


async def test_automation_config_roundtrip_and_teach_extraction(api, db):
    '''Automation settings save partially (nothing hardcoded), and the
    teach-phrase extractor is driven entirely by the saved config.'''
    from sirchatalot import automation as auto

    defaults = await (await api.get('/api/automation')).json()
    assert defaults['calculator_enabled'] is True
    assert defaults['teach_enabled'] is True
    assert 'broadcast_groups' in defaults['approval_tools']

    saved = await (await api.post('/api/automation', json={
        'teach_phrases': ['sikho ke'],
        'deterministic_image_phrases': ['pic banao'],
        'approval_tools': ['schedule_message', 'not_a_tool'],
        'calculator_enabled': False})).json()
    assert saved['teach_phrases'] == ['sikho ke']
    assert saved['approval_tools'] == ['schedule_message']
    assert saved['calculator_enabled'] is False
    # Partial save: untouched keys keep their value.
    saved = await (await api.post('/api/automation', json={
        'teach_enabled': False})).json()
    assert saved['teach_phrases'] == ['sikho ke']
    assert saved['teach_enabled'] is False
    assert auto.extract_teach('sikho ke always greet in Hindi', saved) is None
    saved = await (await api.post('/api/automation', json={
        'teach_enabled': True})).json()
    assert auto.extract_teach('sikho ke always greet in Hindi', saved) \
        == 'always greet in Hindi'


async def test_lead_detection_stage_and_prompt(api, db):
    '''Lead stages come only from the configured patterns; the prompt
    line carries the ladder and the contained note into the system
    prompt so a completed rung is never re-asked.'''
    from sirchatalot import leads

    cfg = await (await api.post('/api/leads/config', json={
        'joined_patterns': ['join kar liya'],
        'deposit_patterns': ['paise de diye'],
        'joined_label': 'Member ban gaya',
        'deposit_label': 'Payment ho gayi'})).json()
    assert cfg['joined_patterns'] == ['join kar liya']

    snap = await leads.record_message(db, 9091, 'maine join kar liya ab')
    assert snap['joined'] is True and snap['stage'] == 2
    assert snap['label'] == 'Member ban gaya'
    # No repeat question: the prompt line says the rung is done.
    snap = await leads.record_message(db, 9091, 'haan paise de diye')
    assert snap['stage'] == 3 and snap['deposit'] is True
    line = await leads.prompt_line(db, 9091)
    assert 'stage=3' in line and 'deposit=yes' in line
    # Contained note appears only when the objection was removed.
    await leads.set_flag(db, 9091, 'contained')
    line = await leads.prompt_line(db, 9091)
    assert 'never push them to DM' in line.lower() or 'never push' in line.lower()
    # Unrelated text never advances the ladder.
    snap = await leads.record_message(db, 9092, 'hello kya haal hai')
    assert snap['stage'] == 1 and not snap['joined']
    # Config is fully editable: disabling leads stops everything.
    await api.post('/api/leads/config', json={'enabled': False})
    assert await leads.record_message(db, 9093, 'join kar liya') is None
    assert await leads.prompt_line(db, 9091) == ''


async def test_calculator_is_safe_and_deterministic():
    '''Arithmetic evaluates exactly, and anything beyond simple maths
    (imports, attribute access, files) is blocked by the AST whitelist.'''
    from sirchatalot.tools import calculator as calc

    assert calc.evaluate('(1200 + 450) * 3 / 2') == '2475'
    assert calc.evaluate('x = 5\nx ** 2') == '25'
    for dangerous in ("__import__('os').system('dir')",
                      "open('x.txt')",
                      "import os"):
        with pytest.raises(Exception):
            calc.evaluate(dangerous)
    assert calc.is_arithmetic_expression('24 * 7 + 3') is True
    assert calc.is_arithmetic_expression('what is 24 * 7') is False
    assert calc.is_arithmetic_expression('hello') is False


async def test_language_notice_only_on_mismatch(db):
    '''The script detector is generic, and the notice fires only when the
    user's script differs from the configured persona language.'''
    from sirchatalot.chat_manager import ChatManager

    assert ChatManager.detect_script('hello there') == 'Latin'
    assert ChatManager.detect_script('नमस्ते कैसे हो') == 'Devanagari'
    assert ChatManager.detect_script('سلام دنیا') == 'Arabic'
    assert ChatManager.detect_script('12345 !!!') == ''

    persona = PersonaStore(db)
    manager, _registry = make_manager(db, [], persona=persona)
    # No persona language configured yet: no notice.
    assert await manager._language_notice('नमस्ते') == ''
    # Configure English as the persona language: a Devanagari message
    # produces the notice, an English one does not.
    await persona.save_persona({'language': 'English'})
    notice = await manager._language_notice('नमस्ते कैसे हो')
    assert 'Devanagari' in notice and 'English' in notice
    assert await manager._language_notice('hello') == ''
    # Operator switch turns it off.
    await db.set_setting('automation_config', {'language_notice_enabled': False})
    assert await manager._language_notice('नमस्ते') == ''
    await db.set_setting('automation_config', {})


async def test_deterministic_routing_skips_the_model(db):
    '''Pure arithmetic is answered by the calculator directly (no model
    turn: the scripted engine is never consumed), and turning the
    feature off restores the normal model path.'''
    manager, registry = make_manager(db, [])
    outcome = await manager.process_text(999001, '24 * 7 + 3')
    assert outcome is not None and '171' in outcome.text
    assert registry.engines['primary'].calls == []
    # Operator switch: off → deterministic path skipped, model runs.
    await db.set_setting('automation_config',
                         {'deterministic_enabled': False})
    registry.engines['primary'].script.append(
        __import__('tests.test_agent', fromlist=['text_result']).text_result('model answer'))
    outcome = await manager.process_text(999001, '24 * 7 + 3')
    assert outcome.text == 'model answer'
    assert len(registry.engines['primary'].calls) == 1


async def test_approval_gate_pauses_then_executes_once(api, db):
    '''A sensitive tool call is NOT executed before approval; approving
    runs it exactly once and a second approval is refused.'''
    from sirchatalot import approvals
    from sirchatalot.tools import ToolContext, registry

    async def fake_handler(tool, args, ctx):
        return await approvals.create(
            db, actor_id=ctx.user_id, tool=tool, args=args)

    ctx = ToolContext(user_id=0, db=db, approval_handler=fake_handler,
                      automation={'approval_tools': ['broadcast_groups']})
    result = await registry.dispatch(ctx, 'broadcast_groups',
                                     json.dumps({'message': 'hello'}))
    assert result.approval_token and 'NOT been executed' in result.for_model
    pending = await approvals.get(db, result.approval_token)
    assert pending['status'] == 'pending'

    first = await approvals.decide(db, result.approval_token, 0, True)
    assert first['status'] == 'approved' and first['transitioned'] is True
    executed = await approvals.execute_approved(db, pending)
    # No bot is wired here, so the tool reports unavailability instead
    # of pretending to broadcast.
    assert 'not available' in executed['text']
    second = await approvals.decide(db, result.approval_token, 0, True)
    assert second['transitioned'] is False   # never runs twice


async def test_group_events_record_and_remove_members(db, monkeypatch):
    '''Join/add service messages record BOTH the added user and the
    adder (with identity), and a chat_member leave removes the user —
    so member lists/tag-all grow with real group activity.'''
    from types import SimpleNamespace

    import sirchatalot.tg.handlers as handlers
    CHAT = -100888
    groups = GroupStore(db)
    services = SimpleNamespace(groups=groups, db=db)
    monkeypatch.setattr(handlers, 'get_services', lambda context: services)
    await db.collection('group_welcomes').update_one(
        {'_id': str(CHAT)},
        {'$set': {'_id': str(CHAT), 'enabled': True,
                  'text': 'Welcome {mention}!', 'button_label': 'B',
                  'media': None}},
        upsert=True)

    class FakeBot:
        id = 999
        username = 'Jazzudi_bot'

        def __init__(self):
            self.sent = []

        async def send_message(self, chat_id, text=None, **kwargs):
            self.sent.append((chat_id, text, kwargs))

        async def get_member_count(self, chat_id):
            return 9

    def mk(uid, first):
        return SimpleNamespace(id=uid, first_name=first, last_name='L',
                               username='u%d' % uid, is_bot=False)

    chat_ns = SimpleNamespace(id=CHAT, title='Rec Group', type='supergroup')
    context = SimpleNamespace(bot=FakeBot())
    svc = SimpleNamespace(
        effective_chat=chat_ns,
        effective_message=SimpleNamespace(
            from_user=mk(8801, 'Adder'), new_chat_members=[mk(8802, 'Joined')]))
    await handlers.group_new_members(svc, context)
    rec = await groups.get_group(CHAT)
    assert set(rec['member_ids']) == {8801, 8802}
    prof = await db.collection('users').find_one({'_id': 8802})
    assert prof and 'Joined' in prof.get('full_name', '')

    left_update = SimpleNamespace(
        effective_chat=chat_ns,
        chat_member=SimpleNamespace(
            old_chat_member=SimpleNamespace(status='member'),
            new_chat_member=SimpleNamespace(
                status='left', user=mk(8802, 'Joined'))),
        my_chat_member=None)
    await groups.set_setting(CHAT, 'goodbye_message', 'Goodbye {name}, see you soon!')
    await handlers.chat_member(left_update, context)
    # Goodbye goes out in link form (HTML mention), like welcomes.
    _, bye_text, bye_kwargs = context.bot.sent[-1]
    assert bye_kwargs.get('parse_mode') == 'HTML'
    assert '<a href="tg://user?id=8802">Joined</a>' in bye_text
    rec = await groups.get_group(CHAT)
    assert 8802 not in rec['member_ids'] and 8801 in rec['member_ids']

    # Disabled welcome doc also silences the goodbye message.
    await db.collection('group_welcomes').update_one(
        {'_id': str(CHAT)}, {'$set': {'enabled': False}})
    sent_before = len(context.bot.sent)
    left_adder = SimpleNamespace(
        effective_chat=chat_ns,
        chat_member=SimpleNamespace(
            old_chat_member=SimpleNamespace(status='member'),
            new_chat_member=SimpleNamespace(
                status='left', user=mk(8801, 'Adder'))),
        my_chat_member=None)
    await handlers.chat_member(left_adder, context)
    assert len(context.bot.sent) == sent_before
    rec = await groups.get_group(CHAT)
    assert 8801 not in rec['member_ids']


def test_audience_route_uses_skeleton_and_light_loader():
    '''Audience paints instantly (cache or skeleton) and refreshes only
    users/groups in the background instead of gating on the full
    10-endpoint loadCore.'''
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    for marker in ('audSkeletonHtml', 'loadAudienceData', '_audienceLoaded',
                   "state._audienceLoaded=results[1].status==='fulfilled'"):
        assert marker in html, marker
    assert "key==='audience'){loadCore()" not in html
    assert 'audSkeletonHtml()' in html
    # Welcome cards live inside Audience with their own controls.
    for marker in ('id="pwEnabled"', 'id="pwText"', 'id="pwMediaFile"',
                   'id="pwPreview"', 'data-act="pw-save"',
                   'id="gwEnabled"', 'id="gwGroup"', 'id="gwText"',
                   'id="gwButton"', 'id="gwMediaFile"', 'id="gwPreview"',
                   'data-act="gw-save"', 'Jazmin se baat kro 💬',
                   'loadWelcomeCards', 'savePrivateWelcome',
                   'saveGroupWelcome', '{member_count}',
                   "join('<br>')", 'pw-preview-media', 'pwPreviewUrl',
                   'all_except_admins', 'Everyone except admins',
                   'gtag-user', 'gdm-user', 'gmDmText',
                   'Members — Bot start / Personal DM',
                   'data-act="gw-tag-all"', 'Tag all members in group',
                   '/tag-all', "addEventListener('change',()=>saveGroupWelcome())",
                   'Group member sync (MTProto)', 'data-act="mt-save"',
                   'data-act="gw-sync-members"', 'Sync members from Telegram',
                   '/api/settings/mtproto', '/sync-members', 'loadMtprotoSettings',
                   'Automation &amp; Agent tools', 'id="autoCard"',
                   'data-act="auto-save"', 'data-approval="broadcast_groups"',
                   'id="autoImgPhrases"', 'id="autoTeachPhrases"',
                   'loadAutomationCard', 'saveAutomationCard', '/api/automation',
                   'Lead Funnel', 'id="leadCard"', 'data-act="lead-save"',
                   'id="leadJoinedPatterns"', 'id="leadDepositPatterns"',
                   'id="leadPromptTemplate"', 'loadLeadCard', 'saveLeadCard',
                   '/api/leads/config', 'renderApprovalCard', 'approve-tool',
                   '/api/chat/approve',
                   "addEventListener('change',()=>savePrivateWelcome())",
                   'data-nav="quick"', 'render:renderQuickReplies',
                   'renderQuickReplies', 'qrEditorHtml', 'qrCardHtml',
                   'data-act="qr-new"', 'data-act="qr-suggest"',
                   'data-act="qr-approve"', 'suggestQuickReplies',
                   'saveQuickReply', '/api/quick-replies'):
        assert marker in html, marker


def test_models_form_prefilled_from_saved_model():
    '''Connect form is prefilled from the saved model, not rendered empty.'''
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    assert 'const curModel=' in html
    assert 'id="localBaseUrl" value="${esc(curModel.base_url||\'\')}"' in html
    assert 'id="localModelName" value="${esc(curModel.model||\'\')}"' in html
    assert 'id="localVision" ${curModel.vision?' in html
    assert 'id="localTools" ${curModel.tools===false?' in html
    # Prefill prefers the current/default model and unsaved form edits
    # survive a refresh via a localStorage draft.
    assert "x.name===m.current" in html and "x.name===m.default" in html
    assert 'MODEL_FORM_KEY' in html and 'attachModelFormDraft' in html
    assert 'clearModelFormDraft' in html


def test_help_contains_no_admin_commands(db):
    '''/help is sent to admins only; regular users get no command list.'''
    center, *_ = make_center(db)
    loop = asyncio.get_event_loop()
    help_text = loop.run_until_complete(center.execute('help', ctx(42)))
    # Regular users receive nothing — not even the customer-facing list
    assert help_text.text == ''
    assert 'Available commands' not in help_text.text
    assert '/start' not in help_text.text
    assert '/stop' not in help_text.text
    # The configured admin (999) still receives the full command list
    admin_help = loop.run_until_complete(center.execute('help', ctx(999)))
    assert 'Available commands' in admin_help.text
    assert '/start - Start the bot and show the welcome message' in admin_help.text
    assert '/help - Show the commands available to you' in admin_help.text
    assert '/websearch - Search the web' in admin_help.text
    assert '/stop' in admin_help.text


def test_start_does_not_append_commands_for_regular_users(db):
    '''/start welcome carries the command list for admins only.'''
    center, *_ = make_center(db)
    loop = asyncio.get_event_loop()
    regular = loop.run_until_complete(center.execute('start', ctx(42)))
    assert 'Available commands' not in regular.text
    admin = loop.run_until_complete(center.execute('start', ctx(999)))
    assert 'Available commands' in admin.text


async def test_command_menu_sent_to_admins_only(db):
    '''set_my_commands: empty default scope, menu scoped to each admin.'''
    from telegram import BotCommandScopeChat, BotCommandScopeDefault

    from sirchatalot.app import configured_admin_ids, set_command_menu
    cfg = make_config(telegram={'token': 't', 'admin_id': 999,
                                'admin_ids': [999, 555]})
    assert configured_admin_ids(cfg) == [999, 555]
    calls = []

    class FakeBot:
        async def set_my_commands(self, commands, scope=None, **kwargs):
            calls.append((list(commands), scope))

    await set_command_menu(FakeBot(), cfg, db)
    assert len(calls) == 3
    assert calls[0][0] == []
    assert isinstance(calls[0][1], BotCommandScopeDefault)
    scoped = calls[1:]
    assert [scope.chat_id for _, scope in scoped] == [999, 555]
    assert all(isinstance(scope, BotCommandScopeChat) for _, scope in scoped)
    names = {name for name, _ in scoped[0][0]}
    assert names == {'start', 'help', 'websearch'}

    # With no admins configured the menu is hidden from everyone
    calls.clear()
    cfg_no_admin = make_config(telegram={'token': 't'})
    await set_command_menu(FakeBot(), cfg_no_admin, db)
    assert len(calls) == 1
    assert calls[0][0] == []
    assert isinstance(calls[0][1], BotCommandScopeDefault)


def test_command_center_absent_from_dashboard_html():
    '''Command Center navigation item is removed from dashboard HTML.'''
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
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
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    assert 'Chat with SirChatalot' not in html
    assert 'Message SirChatalot' not in html
    assert 'SirChatalot error' not in html
    assert "?'You':esc(state.status?.model||'Assistant')" in html


def test_prompt_setup_has_complete_example_and_sliders():
    '''Behaviour screen ships a full neutral example and range controls.'''
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    assert 'COMPLETE_PROMPT_EXAMPLE' in html
    assert 'data-act="prompt-example"' in html
    assert 'type="range"' in html
    for section in ('## Greeting', '## Persona', '## Environment & Situation',
                    '## Objective', '## Speaking Style Rules', '## Facts',
                    '## Conversation Guidelines', '## Guardrails'):
        assert section in html, section
    # clean single-box structure controls: section chips + priority badge
    assert 'id="instSections"' in html and 'data-inst="${k}"' in html
    assert 'oninput="onInstructionInput(this)"' in html
    assert '>Priority</em>' in html
    assert 'updateInstructionIndicators()' in html
    # a prompt-created style is saved before groups and runtime are applied
    assert (html.index("instruction_text:givenPrompt") <
            html.index("await post('/api/groups',{global:true,settings:patch.groups})") <
            html.index("await post('/api/behaviour',patch.runtime)"))
    # the prompt draft survives re-renders and the action is labelled Update
    assert 'PROMPT_KEY' in html
    assert 'localStorage.setItem(PROMPT_KEY' in html
    assert 'localStorage.getItem(PROMPT_KEY' in html
    # the given prompt is also persisted server-side and shown back in the box
    assert 'd.describe_prompt' in html
    # telegram login flow + UI are removed (open dashboard, no login)
    assert 'onTelegramAuth' not in html
    assert '/api/auth/telegram' not in html
    assert 'id="loginOverlay"' not in html
    assert 'data-act="show-login"' not in html
    assert 'id="botSwitcherWrap"' in html
    assert 'uc-row' in html and 'botRowsHtml' in html
    assert 'id="botSwitcher"' not in html
    assert '/api/bots/switch' in html
    assert 'id="newBotToken"' in html
    assert 'bot-switch-pill' in html and 'bsp-plus' in html
    assert '{describe_prompt:givenPrompt}' in html
    assert "describe_prompt:''" in html
    assert 'Update</button>' in html
    assert 'GENERATE PREVIEW' not in html
    for marker in ('data-act="group-member"', 'data-act="group-message"',
                   'blockedKeywords', 'id="bcDate"', 'id="bcTime"',
                   'group-owner-remove', 'data-act="lesson-add"',
                   'id="learningHistory"', '/api/learning/run',
                   '/api/learning/history', 'id="lAutoLearn"',
                   'Group defaults', 'data-act="group-defaults"',
                   'abuseWords', 'fraudPhrases', 'blockedLinks', 'allowedLinks',
                   'script ki built-in values pehle se bhari hui hain',
                   'script ki built-in phrases pehle se bhari hui hain',
                   'data-act="save-identity"', 'data-act="save-behaviour"',
                   'data-act="model-connect"', 'data-act="tg-save"'):
        assert marker in html, marker
    # dead legacy navigation entries never come back
    for gone in ('data-section="groups"', 'data-section="access"',
                 'data-section="users"', 'data-section="files"',
                 'data-section="image"', 'data-section="audio"',
                 'data-section="commands"'):
        assert gone not in html


def test_prompt_example_matches_current_agent_rules():
    '''The Load example template is ready-to-use current Hinglish copy:
    media-first, short bubbles, both links, correct profit wording, group
    all_except_admins and no invented-proof/guarantee lines.'''
    with open('web/dashboard.html', 'r', encoding='utf-8') as f:
        html = f.read()
    start = html.index('const COMPLETE_PROMPT_EXAMPLE=`') \
        + len('const COMPLETE_PROMPT_EXAMPLE=`')
    end = html.index('`;', start)
    example = html[start:end]
    for section in ('## Greeting', '## Persona', '## Environment & Situation',
                    '## Objective', '## Speaking Style Rules', '## Facts',
                    '## Conversation Guidelines', '## Guardrails'):
        assert section in example, section
    for needle in (
            'all_except_admins',
            'https://t.me/+kKXC7tvKn95jNjVl',
            'https://spursbb.live/access/signup?id=757702',
            '2%–5%', '3.5%', '~7%',
            'Match profit daily vary ho sakta hai.',
            '**bold**', '*italic*',
            '1 line', '2 short bubbles', 'unlimited',
            'matching saved file/photo seedha short caption',
            'Group Join', 'Platform Signup',
            'profit-first', 'No physical office'):
        assert needle in example, needle
    for stale in ('₹10,000 × 2% = ₹200 daily',
                  '2% ke hisaab se ₹200 daily banta hai',
                  '[Bot name]', '[Company name]',
                  '100% risk-free', 'money-back guarantee'):
        assert stale not in example, stale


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
    # /websearch is admin-only now; the configured admin (999) runs it.
    result = await center.execute('websearch', ctx(999, args=['acme']))
    assert result.ok
    assert calls == ['acme']
    assert 'https://acme.test' in result.text


async def test_customer_help_sends_no_commands(db):
    '''Normal-user /help sends no command list; admins still get it.'''
    center, *_ = make_center(db)
    result = await center.execute('help', ctx(42))
    commands = [line.split(' - ', 1)[0].strip()
                for line in result.text.splitlines()
                if line.strip().startswith('/')]
    assert commands == []
    assert result.text == ''
    admin = await center.execute('help', ctx(999))
    assert '/websearch' in admin.text


async def test_general_user_cannot_run_admin_commands(db):
    '''Customer-facing commands are admin-only now: a regular user gets
    no execution (and /help stays completely silent), while a group
    owner — an administrator — is not permission-denied.'''
    center, persona, groups, cfg = make_center(db)
    for name in ('help', 'pdf', 'document', 'details', 'websearch'):
        result = await center.execute(
            name, ctx(42, args=['x'] if name == 'websearch' else []))
        assert not result.ok and not result.executed, name
    assert (await center.execute('help', ctx(42))).text == ''
    denied = await center.execute('websearch', ctx(42, args=['acme']))
    assert 'permission' in denied.text.casefold()
    await groups.add_global_owner(777)
    owner_result = await center.execute('websearch', ctx(777, args=['acme']))
    assert 'permission' not in owner_result.text.casefold()


async def test_secondary_configured_admin_is_master(db):
    '''admin_ids entries are master admins too, and the reserved
    dashboard actors stop being master once any admin is configured.'''
    cfg = make_config(telegram={'token': 't', 'admin_ids': [555]})
    center = CommandCenter(cfg, db, PersonaStore(db), GroupStore(db))
    assert await center.role_for(555) == ROLE_MASTER
    assert await center.role_for(999) == ROLE_USER
    assert await center.role_for(0) == ROLE_USER
    help_result = await center.execute('help', ctx(555))
    assert 'Available commands' in help_result.text


async def test_non_spec_telegram_commands_are_admin_only(db):
    '''Slash commands outside the Command Center (/statistics,
    /imagine, ...) are admin-gated too: regular users get no reply and
    no service call, configured admins and global owners run them.'''
    from sirchatalot.tg import handlers

    center, persona, groups, cfg = make_center(db)

    class StubChat:
        def __init__(self):
            self.stats_calls = []

        async def stats_text(self, uid):
            self.stats_calls.append(uid)
            return 'stats'

        async def imagine(self, uid, prompt):
            return (None, 'should not run')

    chat = StubChat()
    services = Services(cfg=cfg, db=db, registry=None, chat=chat,
                        persona=persona, groups=groups, commands=center)
    context = FakeContext(services)
    assert await handlers._actor_is_admin(
        FakeUpdate('/statistics', 42), context) is False
    assert await handlers._actor_is_admin(
        FakeUpdate('/statistics', 999), context) is True
    await groups.add_global_owner(777)
    assert await handlers._actor_is_admin(
        FakeUpdate('/statistics', 777), context) is True

    upd = FakeUpdate('/statistics', 42)
    await handlers.statistics_command(upd, context)
    assert upd.message.replies == [] and chat.stats_calls == []

    upd = FakeUpdate('/statistics', 999)
    await handlers.statistics_command(upd, context)
    assert chat.stats_calls == [999] and upd.message.replies == ['stats']

    upd = FakeUpdate('/imagine a cat', 42)
    await handlers.imagine_command(upd, context)
    assert upd.message.replies == []


async def test_audience_ids_ignore_stats_only_phantoms(api, db):
    '''A stats-only id (no profile/history/memory/membership) is not an
    audience user, and statistics totals cover audience ids only —
    reserved dashboard actors never inflate the numbers.'''
    await db.set_user_identity(111, 'Real User', 'real')
    await db.collection('stats').update_one(
        {'_id': 111}, {'$set': {'messages_sent': 3}}, upsert=True)
    await db.collection('stats').update_one(
        {'_id': 222}, {'$set': {'messages_sent': 5}}, upsert=True)
    await db.collection('stats').update_one(
        {'_id': 0}, {'$set': {'messages_sent': 7}}, upsert=True)
    users = await (await api.get('/api/users')).json()
    ids = {u['id'] for u in users['users']}
    assert '111' in ids and '222' not in ids and '0' not in ids
    stats = await (await api.get('/api/statistics')).json()
    assert stats['users'] == len(ids)
    assert stats['totals']['messages_sent'] == 3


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
