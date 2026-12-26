'''
DB-backed persona, behaviour, learning and personal-chat settings.

Nothing here is hardcoded into the conversation pipeline: every value is read
from MongoDB (shared settings collection), can be edited in the dashboard and
survives restarts. The built-in defaults are intentionally safe and contain no
financial promises, guarantees or invented company details.

The base persona prompt is immutable from the learning tools: lessons are kept
in a separate document and only appended to the prompt at build time.
'''

from __future__ import annotations

import copy
import re
import secrets
from datetime import datetime, timezone

from sirchatalot.db import Database
from sirchatalot.logging_setup import get_logger

logger = get_logger('persona')

# Single instruction page (Sarvam/Indus-style): one structured document that
# controls the whole agent. Keys are stable; titles are display labels.
# Guardrails (last) override every other section and every other setting.
INSTRUCTION_SECTIONS = (
    ('greeting', 'Greeting'),
    ('persona', 'Persona'),
    ('environment', 'Environment & Situation'),
    ('objective', 'Objective'),
    ('speaking_style', 'Speaking Style Rules'),
    ('facts', 'Facts'),
    ('conversation_guidelines', 'Conversation Guidelines'),
    ('guardrails', 'Guardrails'),
)
INSTRUCTION_SECTION_KEYS = tuple(key for key, _ in INSTRUCTION_SECTIONS)

# Explicit precedence rule. It is kept inside Guardrails (the controlling
# section) and rendered at the very end of the prompt, after every other
# instruction, so it overrides any conflicting line elsewhere.
GUARDRAILS_PRIORITY_RULE = (
    'Priority: Guardrails override every other section and every other '
    'setting in this prompt. If any instruction conflicts with Guardrails, '
    'follow Guardrails.'
)

_SECTION_TITLE_BY_KEY = dict(INSTRUCTION_SECTIONS)
_SECTION_ALIASES = {
    'greeting': 'greeting', 'greetings': 'greeting',
    'persona': 'persona',
    'environment & situation': 'environment',
    'environment and situation': 'environment',
    'environment': 'environment', 'situation': 'environment',
    'objective': 'objective', 'objectives': 'objective',
    'speaking style rules': 'speaking_style', 'speaking style': 'speaking_style',
    'style': 'speaking_style',
    'facts': 'facts', 'fact': 'facts',
    'conversation guidelines': 'conversation_guidelines',
    'conversation guideline': 'conversation_guidelines',
    'conversation': 'conversation_guidelines', 'guidelines': 'conversation_guidelines',
    'guardrails': 'guardrails', 'guardrail': 'guardrails',
}


def normalized_instruction_sections(persona: dict) -> dict:
    '''The 8 instruction-page sections with safe empty defaults.'''
    raw = (persona or {}).get('instruction_sections') or {}
    if not isinstance(raw, dict):
        raw = {}
    return {key: str(raw.get(key) or '').strip()
            for key in INSTRUCTION_SECTION_KEYS}


def _section_heading_key(line: str) -> str:
    '''Map a heading line (## Persona / **Facts** / Objective:) to its key.'''
    candidate = str(line or '').strip()
    if not candidate:
        return ''
    candidate = candidate.lstrip('#').strip()
    if candidate.startswith('**') and candidate.endswith('**'):
        candidate = candidate[2:-2].strip()
    candidate = re.sub(r'^\d+[\.\)]\s*', '', candidate).rstrip(':').strip()
    candidate = re.sub(r'\s+', ' ', candidate)
    return _SECTION_ALIASES.get(candidate.casefold(), '')


def parse_instruction_sections(text: str) -> dict:
    '''Split a single instruction document into the 8 canonical sections.

    Allowed headings are the fixed semantic section titles (or their simple
    aliases). Text before the first recognised heading — or an entire
    free-form prompt with no headings — is kept under Persona so no
    operator text is ever lost. Unknown headings stay inside the current
    section as ordinary content.
    '''
    buckets = {key: [] for key in INSTRUCTION_SECTION_KEYS}
    preamble = []
    current = None
    found_heading = False
    raw = str(text or '').replace('\r\n', '\n').replace('\r', '\n')
    for line in raw.split('\n'):
        key = _section_heading_key(line)
        if key:
            current = key
            found_heading = True
            continue
        if current is None:
            preamble.append(line)
        else:
            buckets[current].append(line)
    sections = {key: '\n'.join(lines).strip()
                for key, lines in buckets.items()}
    if not found_heading:
        sections['persona'] = raw.strip()
        return sections
    pre = '\n'.join(preamble).strip()
    if pre:
        existing = sections.get('persona') or ''
        sections['persona'] = (pre + ('\n\n' + existing if existing else '')).strip()
    return sections


def _with_priority_rule(guardrails: str) -> str:
    body = str(guardrails or '').strip()
    if 'guardrails override every other' in body.casefold():
        return body
    return (GUARDRAILS_PRIORITY_RULE + ('\n' + body if body else '')).strip()


def render_instruction_document(sections: dict, *,
                                include_priority: bool = True) -> str:
    '''Render canonical section dict back into the single ordered document.'''
    parts = []
    for key, title in INSTRUCTION_SECTIONS:
        body = str((sections or {}).get(key) or '').strip()
        if key == 'guardrails' and include_priority:
            body = _with_priority_rule(body)
        if body:
            parts.append(f'## {title}\n{body}')
    return '\n\n'.join(parts).strip()


def normalize_instruction_text(text: str, *,
                               include_priority: bool = True) -> str:
    '''Enforce fixed semantic sections + explicit Guardrails precedence.

    Any free-form instruction is folded into the canonical section structure
    in the fixed order, and Guardrails always carries the priority rule.
    '''
    raw = str(text or '').replace('\r\n', '\n').replace('\r', '\n').strip()
    if not raw:
        return ''
    sections = parse_instruction_sections(raw)
    return render_instruction_document(
        sections, include_priority=include_priority)


def effective_instruction_sections(persona: dict) -> dict:
    '''Sections from the canonical single box, falling back to legacy data.'''
    text = str((persona or {}).get('instruction_text') or '').strip()
    if text:
        return parse_instruction_sections(text)
    return normalized_instruction_sections(persona)


def compose_instruction_text(persona: dict) -> str:
    '''The ONE instruction text shown in the dashboard's single prompt box.

    Priority: the canonical ``instruction_text`` field, normalised into the
    fixed section structure; otherwise the legacy split fields
    (master_prompt + the 8 sections) composed into the same canonical
    document, so existing bots migrate with zero retyping.'''
    persona = persona or {}
    text = str(persona.get('instruction_text') or '').strip()
    if text:
        return normalize_instruction_text(text)
    sections = normalized_instruction_sections(persona)
    master = str(persona.get('master_prompt') or '').strip()
    if master:
        existing = sections.get('persona') or ''
        sections['persona'] = (master + ('\n\n' + existing if existing else '')).strip()
    if not any(sections.values()):
        return ''
    return render_instruction_document(sections, include_priority=True)


DEFAULT_PERSONA = {
    'name': '',
    'age': None,
    'language': '',
    'company': {
        'name': '',
        'role': '',
        'join_link': '',
        'platform_link': '',
        'end_goal': '',
        'notes': '',
        'facts': [],
    },
    'master_prompt': '',
    'instruction_text': '',
    'instruction_sections': {key: '' for key in INSTRUCTION_SECTION_KEYS},
    'profile_image': '',
    'profile_description': '',
    'styles': {},
    'system_prompts': {'private': '', 'group': ''},
    'keyword_responses': {},
    'fallback': '',
    'prewritten_messages': {
        'welcome': [],
        'left': [],
        'dm_welcome': [],
    },
}

DEFAULT_BEHAVIOUR = {
    'reply_mode': 'mentions',          # all | mentions (group default)
    'max_emojis': 1,
    'unlimited_emojis': False,         # true = no emoji cap at all
    'media': {
        'auto_send_assets': True,       # deliver saved file/photo on natural ask
        'attach_reference_image': True, # topic question + saved image -> photo
    },
    'ignore_bots': False,  # reply to other bots unless the operator toggles this on
    'ignore_stickers': True,
    'ignore_link_only': True,
    'ignore_acknowledgements': True,
    'ignore_endings': True,
    'acknowledgements': [
        'ok', 'okay', 'k', 'thanks', 'thank you', 'thx', 'hmm', 'hmmm',
        'sure', 'yes', 'no', 'haan', 'han', 'theek hai', 'thik hai', 'ji',
    ],
    'endings': [
        'bye', 'goodbye', 'good night', 'gn', 'see you', 'talk later',
        'alvida', 'chalta hu', 'chalti hu',
    ],
    'quality': {
        'enabled': True,
        'max_emojis': 1,
        'strip_markdown_tables': True,
        'max_characters': 3500,
    },
}

DEFAULT_LEARNING = {
    'lessons': [],
    'allowed_links': [],
    'blocked_links': [],
    'link_policy': 'allow',            # allow | block
    'auto_learn': True,                  # learn automatically from chats
}

DEFAULT_PERSONAL = {
    'first_dm_welcome': '',
    'use_hinglish': False,
    'natural_hinglish': False,
    'learning_from_corrections': True,
    'personalised_replies': True,
    'isolated_private_memory': True,
    'no_group_join_pressure': True,
    'full_memory_note': '',
}


def _merge(default, stored):
    '''Recursively merge stored JSON over the safe defaults.'''
    if not isinstance(stored, dict):
        return copy.deepcopy(default)
    out = copy.deepcopy(default)
    for key, value in stored.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _merge_patch(current: dict, patch: dict) -> dict:
    '''Apply a partial settings patch while preserving omitted nested fields.'''
    out = copy.deepcopy(current)
    for key, value in patch.items():
        # These mappings are user-authored key/value registries. An explicit
        # empty object means clear them; it must not behave like an omitted patch.
        if key == 'keyword_responses':
            out[key] = copy.deepcopy(value)
        elif key == 'styles' and isinstance(value, dict):
            styles = copy.deepcopy(out.get('styles') or {})
            for name, style in value.items():
                if style is None:
                    styles.pop(name, None)
                elif isinstance(style, dict) and isinstance(styles.get(name), dict):
                    styles[name] = _merge_patch(styles[name], style)
                else:
                    styles[name] = copy.deepcopy(style)
            out[key] = styles
        elif isinstance(out.get(key), dict) and isinstance(value, dict):
            out[key] = _merge_patch(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _emoji_cap(value, default: int = 1) -> int:
    try:
        return max(0, int(value if value is not None else default))
    except (TypeError, ValueError):
        return default


def emoji_limit(behaviour: dict) -> int | None:
    '''Effective emoji cap for a behaviour document; None means unlimited.'''
    if not isinstance(behaviour, dict):
        return 1
    if behaviour.get('unlimited_emojis'):
        return None
    quality = behaviour.get('quality') or {}
    if isinstance(quality, dict) and quality.get('unlimited_emojis'):
        return None
    behavior_limit = _emoji_cap(behaviour.get('max_emojis', 1))
    if isinstance(quality, dict) and quality.get('enabled'):
        return min(behavior_limit,
                   _emoji_cap(quality.get('max_emojis', behavior_limit),
                              behavior_limit))
    return behavior_limit


class PersonaStore:
    '''Read/write persona, behaviour, learning and personal-chat settings.'''

    def __init__(self, db: Database):
        self.db = db

    # ---- documents ----

    async def _get(self, name: str, default: dict) -> dict:
        return _merge(default, await self.db.get_setting(name))

    async def _save(self, name: str, default: dict, data: dict) -> dict:
        merged = _merge(default, data)
        await self.db.set_setting(name, merged)
        return merged

    async def get_persona(self) -> dict:
        return await self._get('persona', DEFAULT_PERSONA)

    async def save_persona(self, data: dict) -> dict:
        current = await self.get_persona()
        allowed = set(DEFAULT_PERSONA)
        clean = {k: v for k, v in data.items() if k in allowed}
        # An empty prompt means the operator has not configured extra identity
        # instructions. Do not silently replace it with a baked-in persona.
        if 'master_prompt' in clean:
            clean['master_prompt'] = str(clean['master_prompt']).strip()
        if 'instruction_text' in clean:
            # Single-box UI: the instruction text IS the persona prompt.
            # Normalise it into the fixed semantic sections (canonical order,
            # Guardrails with explicit priority rule), then keep master_prompt
            # and instruction_sections in sync so every consumer (prompt_block,
            # greeting fallback, legacy saves) reads the same canonical data.
            raw_text = str(clean.get('instruction_text') or '').strip()[:30000]
            if raw_text:
                text = normalize_instruction_text(raw_text)
                clean['instruction_text'] = text
                clean['master_prompt'] = text
                clean['instruction_sections'] = {
                    key: value[:8000]
                    for key, value in parse_instruction_sections(text).items()
                }
            else:
                # Explicit clear: also drop legacy sections so an old prompt
                # cannot silently reappear from instruction_sections.
                clean['instruction_text'] = ''
                clean['master_prompt'] = ''
                clean['instruction_sections'] = {
                    key: '' for key in INSTRUCTION_SECTION_KEYS}
        if isinstance(clean.get('instruction_sections'), dict):
            clean['instruction_sections'] = {
                key: str(value or '').strip()[:8000]
                for key, value in clean['instruction_sections'].items()
                if key in INSTRUCTION_SECTION_KEYS}
        return await self._save('persona', DEFAULT_PERSONA,
                                _merge_patch(current, clean))

    async def get_behaviour(self) -> dict:
        return await self._get('behaviour', DEFAULT_BEHAVIOUR)

    async def save_behaviour(self, data: dict) -> dict:
        current = await self.get_behaviour()
        allowed = set(DEFAULT_BEHAVIOUR)
        clean = {k: v for k, v in data.items() if k in allowed}
        return await self._save('behaviour', DEFAULT_BEHAVIOUR,
                                _merge_patch(current, clean))

    async def get_learning(self) -> dict:
        return await self._get('learning', DEFAULT_LEARNING)

    async def save_learning(self, data: dict) -> dict:
        current = await self.get_learning()
        allowed = set(DEFAULT_LEARNING)
        clean = {k: v for k, v in data.items() if k in allowed}
        return await self._save('learning', DEFAULT_LEARNING,
                                _merge_patch(current, clean))

    async def get_personal(self) -> dict:
        return await self._get('personal_chat', DEFAULT_PERSONAL)

    async def save_personal(self, data: dict) -> dict:
        current = await self.get_personal()
        allowed = set(DEFAULT_PERSONAL)
        clean = {k: v for k, v in data.items() if k in allowed}
        return await self._save('personal_chat', DEFAULT_PERSONAL,
                                _merge_patch(current, clean))

    # ---- prompt ----

    async def prompt_block(self, *, scope: str = 'private',
                           group: dict | None = None,
                           full_memory: bool = False,
                           style_name: str | None = None) -> str:
        '''Build the editable persona/behaviour/learning block for a chat.'''
        # Callers pass storage scopes ('group:<chat_id>', 'session:<id>');
        # the prompt only knows the two chat kinds. Normalize here so the
        # group system prompt, reply-mode lines and private-memory rules
        # actually apply in group turns (previously 'group:<id>' never
        # matched and group behaviour silently dropped out of the prompt).
        scope_text = str(scope or 'private')
        if scope_text.startswith('group'):
            scope = 'group'
        elif scope_text.startswith('session:'):
            scope = 'private'
        else:
            scope = scope_text
        persona = await self.get_persona()
        behaviour = await self.get_behaviour()
        learning = await self.get_learning()
        personal = await self.get_personal()

        lines = ['\n# Persona']
        # Single-box instruction text is canonical when set. Render every
        # fixed semantic section in order, but hold Guardrails back so it is
        # rendered at the very end of the prompt as the highest-priority block.
        instruction_text = str(persona.get('instruction_text') or '').strip()
        has_instruction = bool(instruction_text)
        guardrail_text = None
        if has_instruction:
            parsed = parse_instruction_sections(instruction_text)
            non_guardrails = {key: value for key, value in parsed.items()
                              if key != 'guardrails'}
            instruction_body = render_instruction_document(
                non_guardrails, include_priority=False)
            master_prompt = instruction_text
            if instruction_body:
                lines.append(instruction_body)
            guardrail_text = parsed.get('guardrails') or ''
        else:
            # Legacy master_prompt (legacy sections render separately below).
            master_prompt = str(persona.get('master_prompt') or '').strip()
            if master_prompt:
                lines.append(master_prompt)
        # Legacy response styles only apply when no canonical single-box
        # instruction exists: instruction_text controls the whole agent.
        if not has_instruction:
            style = (persona.get('styles') or {}).get(style_name or '')
            style_prompt = str(style.get('system_message') or '').strip() if isinstance(style, dict) else ''
            if style_prompt and style_prompt.casefold() not in master_prompt.casefold():
                lines.append('\n# Selected response style')
                lines.append(style_prompt)
        name = str(persona.get('name') or '').strip()
        if name and name.casefold() not in master_prompt.casefold():
            lines.append(f'Your name is {name}.')
        age = persona.get('age')
        if age is not None and str(age) not in master_prompt:
            lines.append(f'Configured age: {age}. Use only if relevant.')
        language = str(persona.get('language') or '').strip()
        if language and language.casefold() not in master_prompt.casefold():
            lines.append(f'Preferred language: {language}.')
        profile_description = str(persona.get('profile_description') or '').strip()
        if profile_description:
            lines.append('\n# Your profile photo')
            lines.append(profile_description)
            lines.append('When someone sends a photo and asks who is in it (ye kon hai / '
                         'who is this / kya ye tum ho), compare it with this profile-photo '
                         'description. The description is only for your internal matching — '
                         'never repeat or paraphrase it unless the user explicitly asks for '
                         'details. If it appears to be the same subject, reply briefly in '
                         'one short sentence that this is you — your own profile photo '
                         '(ye mai hi hu) — without listing appearance, clothing or '
                         'background details as proof or evidence. Describe features only '
                         'when explicitly asked (e.g. "description batao", "kaisa dikhta '
                         'hai", "kya pehna hai"). If it does not match, describe the photo '
                         'normally. Do not claim to recognize real people by name from '
                         'photos.')
        company = persona.get('company') or {}
        facts = [f for f in (company.get('facts') or []) if str(f).strip()]
        if any(str(company.get(k) or '').strip() for k in
               ('name', 'role', 'join_link', 'platform_link', 'end_goal', 'notes')) or facts:
            lines.append('\n# Configured organisation (only use these facts)')
            for key, label in (('name', 'Name'), ('role', 'About'),
                               ('join_link', 'Join link'),
                               ('platform_link', 'Platform link'),
                               ('end_goal', 'End goal'),
                               ('notes', 'Notes')):
                value = str(company.get(key) or '').strip()
                if value:
                    lines.append(f'- {label}: {value}')
            for fact in facts:
                lines.append(f'- Fact: {fact}')
            lines.append('Never add guarantees, returns or claims that are not '
                         'listed above.')

        # Legacy 8-section instruction page (when no canonical single-box
        # instruction_text is stored yet). Rendered after configured
        # organisation facts; Guardrails are held for the final block.
        sections = normalized_instruction_sections(persona)
        if not has_instruction and any(sections.values()):
            lines.append('\n# Instruction page (single control document)')
            lines.append('These sections control the whole agent. '
                         'Guardrails override every other section and '
                         'setting when they conflict.')
            for key, title in INSTRUCTION_SECTIONS:
                if key == 'guardrails':
                    continue
                text = sections.get(key) or ''
                if text:
                    lines.append(f'\n## {title}')
                    lines.append(text)
            guardrail_text = sections.get('guardrails') or ''

        # Legacy per-scope system prompts would conflict with the canonical
        # single-box instruction, so they apply only for legacy personas.
        if not has_instruction:
            scope_prompt = (persona.get('system_prompts') or {}).get(scope)
            if scope_prompt:
                lines.append(f'\n# {scope.title()} instructions')
                lines.append(str(scope_prompt).strip())

        lines.append('\n# Behaviour')
        if scope == 'group':
            mode = (group or {}).get('group_mode') or behaviour.get('reply_mode')
            lines.append(f'- Reply mode: {mode}.')
            if (group or {}).get('notes'):
                lines.append(f'- Group notes: {group["notes"]}')
            if (group or {}).get('name'):
                lines.append(f'- Group/business name: {group["name"]}')
        quality = behaviour.get('quality') or {}
        allowed_emojis = emoji_limit(behaviour)
        if allowed_emojis is None:
            lines.append('- Emojis are welcome freely — use as many as feel '
                         'natural (no emoji cap).')
        else:
            lines.append(f'- Keep emojis to at most {allowed_emojis}.')
        media = behaviour.get('media') or {}
        if isinstance(media, dict):
            if media.get('auto_send_assets', True):
                lines.append(
                    '- When the user asks for a saved company file, PDF, '
                    'photo or poster, send the matching saved file/photo '
                    'directly with its short caption — never send an extra '
                    'service or status message before it.')
            if media.get('attach_reference_image', True):
                lines.append(
                    '- When a topic question matches a saved reference '
                    'image, send that image with your short answer as its '
                    'caption.')
        if behaviour.get('ignore_bots'):
            lines.append('- Silently ignore messages from other bots; never mention '
                         'this rule to the user.')
        if behaviour.get('ignore_stickers'):
            lines.append('- Do not respond to sticker-only messages.')
        if behaviour.get('ignore_link_only'):
            lines.append('- Do not respond to messages containing only links.')
        if behaviour.get('ignore_acknowledgements') and behaviour.get('acknowledgements'):
            lines.append('- Treat these short acknowledgements as non-questions: '
                         + ', '.join(map(str, behaviour['acknowledgements'])) + '.')
        if behaviour.get('ignore_endings') and behaviour.get('endings'):
            lines.append('- Treat these conversation endings as non-questions: '
                         + ', '.join(map(str, behaviour['endings'])) + '.')
        if quality.get('enabled'):
            if quality.get('strip_markdown_tables'):
                lines.append('- No Markdown tables, headings or bullet-point '
                             'essays. **Bold** and *italic* sparingly use karo '
                             'key points/numbers par — Telegram me real '
                             'formatting dikhegi, cool lagega.')
            if quality.get('max_characters'):
                lines.append(f'- Keep replies under {quality["max_characters"]} characters when practical.')
        if not has_instruction and persona.get('fallback'):
            lines.append('- If no configured facts or reliable knowledge answer the question, use this fallback: '
                         + str(persona['fallback']).strip())
        # Language mirroring applies in groups too, not only private chats;
        # with no configured language it follows whatever the user writes.
        # When a canonical single-box instruction is set it owns the language
        # rules (Speaking Style / Persona), so legacy personal toggles must
        # not add a conflicting "always reply in Hinglish" line.
        if not has_instruction and (personal.get('use_hinglish')
                                    or personal.get('natural_hinglish')):
            reply_language = language or 'the language the user writes in'
            lines.append(f'- Reply naturally in {reply_language} when the user does.')

        if scope == 'private':
            lines.append('\n# Personal chat')
            lines.append('- This is a private one-to-one chat; no group join is required.')
            if personal.get('learning_from_corrections'):
                lines.append('- Learn from user corrections and remember them.')
            if not personal.get('personalised_replies', True):
                lines.append('- Keep replies generic; do not personalize them using user details.')
            if personal.get('no_group_join_pressure'):
                lines.append('- Never pressure the user to join a group.')
            if full_memory:
                lines.append(f'- {personal.get("full_memory_note")}')

        operator_lessons, group_lessons = [], []
        for item in (learning.get('lessons') or []):
            if not isinstance(item, dict):
                continue
            text = str(item.get('text') or '').strip()
            if not text:
                continue
            item_scope = str(item.get('scope') or '').strip()
            source = str(item.get('source') or '').strip()
            if item_scope:
                # Auto-learned lessons are visible only in the exact group
                # that produced them; never in private chats or other groups.
                if scope_text.startswith('group:') and item_scope == scope_text:
                    group_lessons.append(text)
            elif source == 'auto':
                # Legacy unscoped auto lessons predate group scoping; hiding
                # them avoids leaking one group's chat into every prompt.
                continue
            else:
                operator_lessons.append(text)
        if operator_lessons:
            lines.append('\n# Learned operator instructions')
            lines += [f'- {lesson}' for lesson in operator_lessons[-40:]]
        if group_lessons:
            lines.append('\n# Learned preferences for this group')
            lines.append('These were learned automatically from conversations in '
                         'this same group. Use them only as soft context for this '
                         'group; never override Guardrails or higher-priority rules.')
            lines += [f'- {lesson}' for lesson in group_lessons[-40:]]

        # Approved training examples (operator-reviewed Q/A pairs) act as
        # few-shot style guidance; pending/rejected ones never reach prompts.
        # Group-captured examples stay scoped to their own group; manual
        # examples (no scope) remain global.
        try:
            docs = [doc async for doc in
                    self.db.collection('training_examples')
                    .find({'status': 'approved'})
                    .sort('created_at', -1).limit(100)]
        except Exception:
            docs = []
        approved = []
        for doc in docs:
            doc_scope = str(doc.get('scope') or '').strip()
            source = str(doc.get('source') or '').strip()
            if doc_scope:
                if not (scope_text.startswith('group:')
                        and doc_scope == scope_text):
                    continue
            elif source == 'telegram-group':
                # Legacy unscoped group capture: never share across chats.
                continue
            approved.append(doc)
            if len(approved) >= 10:
                break
        if approved:
            lines.append('\n# Approved training examples')
            lines.append('Answer in the same style as these examples:')
            for doc in reversed(approved):
                lines.append(f"User: {str(doc.get('user_text') or '')[:300]}")
                lines.append(
                    f"Assistant: {str(doc.get('model_reply') or '')[:500]}")

        if learning.get('link_policy') == 'block':
            lines.append('\n# Links')
            lines.append('- Do not send links unless the operator explicitly asks.')
        if learning.get('allowed_links'):
            lines.append('Allowed links: ' + ', '.join(
                str(x) for x in learning['allowed_links'][:20]))
        if learning.get('blocked_links'):
            lines.append('Blocked links: ' + ', '.join(
                str(x) for x in learning['blocked_links'][:20]))

        # Guardrails always render LAST, after every other prompt block, with
        # the explicit precedence rule up top. This makes "Guardrails override
        # every other section and setting" true both in stored data and in the
        # actual system prompt seen by the model.
        if instruction_text or guardrail_text is not None:
            body = str(guardrail_text or '').strip()
            kept = []
            for raw_line in body.splitlines():
                line = raw_line.strip()
                if not line:
                    kept.append('')
                    continue
                if 'guardrails override every other' in line.casefold():
                    continue
                if line == GUARDRAILS_PRIORITY_RULE:
                    continue
                kept.append(raw_line)
            body = '\n'.join(kept).strip()
            lines.append(
                '\n## Guardrails (highest priority — overrides every other '
                'section and setting)')
            lines.append(GUARDRAILS_PRIORITY_RULE)
            if body:
                lines.append(body)
        return '\n'.join(lines)

    # ---- messages / quality ----

    @staticmethod
    def _pick(messages, name: str, bot_name: str) -> str:
        if not messages:
            return ''
        template = secrets.choice(messages) if len(messages) > 1 else messages[0]
        return (str(template).replace('{name}', name or 'there')
                .replace('{bot}', bot_name or 'the bot'))

    async def render_message(self, kind: str, *, name: str = '',
                             bot_name: str = '') -> str:
        persona = await self.get_persona()
        personal = await self.get_personal()
        has_instruction = bool(str(persona.get('instruction_text') or '').strip())
        # Canonical instruction Greeting wins for welcome messages when set;
        # legacy prewritten/first_dm_welcome fields are fallback-only.
        if has_instruction and kind in ('dm_welcome', 'welcome'):
            greeting = effective_instruction_sections(persona).get('greeting') or ''
            first_line = next((ln.strip() for ln in greeting.splitlines()
                               if ln.strip()), '')
            if first_line:
                return self._pick([first_line], name,
                                  bot_name or str(persona.get('name') or 'the bot'))
        if kind == 'dm_welcome' and personal.get('first_dm_welcome'):
            template = str(personal['first_dm_welcome'])
            return (template.replace('{name}', name or 'there')
                    .replace('{bot}', bot_name or str(persona.get('name') or 'the bot')))
        messages = (persona.get('prewritten_messages') or {}).get(kind) or []
        picked = self._pick(messages, name,
                            bot_name or str(persona.get('name') or 'the bot'))
        if picked:
            return picked
        # Legacy instruction-page Greeting (when no canonical instruction_text
        # exists yet) is the DM-welcome fallback: its first non-empty line is
        # the exact opening message ({name} supported).
        if kind in ('dm_welcome', 'welcome') and not has_instruction:
            greeting = effective_instruction_sections(persona).get('greeting') or ''
            first_line = next((ln.strip() for ln in greeting.splitlines()
                               if ln.strip()), '')
            if first_line:
                return self._pick([first_line], name,
                                  bot_name or str(persona.get('name') or 'the bot'))
        return picked

    async def keyword_reply(self, text: str) -> str | None:
        persona = await self.get_persona()
        # A canonical instruction_text supersedes legacy keyword_responses;
        # the model (following the instruction) handles the whole agent.
        if str(persona.get('instruction_text') or '').strip():
            return None
        replies = persona.get('keyword_responses') or {}
        lowered = (text or '').casefold()
        for keyword, reply in replies.items():
            keyword = str(keyword).strip()
            if keyword and keyword.casefold() in lowered:
                return str(reply)
        return None

    async def apply_quality(self, text: str) -> str:
        behaviour = await self.get_behaviour()
        quality = behaviour.get('quality') or {}
        if not quality.get('enabled', True) or not text:
            return text
        out = text
        if quality.get('strip_markdown_tables'):
            # Only table rows/headings are stripped: **bold** and *italic*
            # stay — they render as real Telegram formatting and make the
            # reply look lively instead of plain.
            out = re.sub(r'^\s*\|.*\|\s*$', '', out, flags=re.MULTILINE)
            out = re.sub(r'(?m)^\s{0,3}#{1,6}\s+', '', out)
            out = re.sub(r'\n{3,}', '\n\n', out)
        allowed_emojis = emoji_limit(behaviour)
        if allowed_emojis is not None:
            out = _limit_emojis(out, allowed_emojis)
        max_chars = int(quality.get('max_characters') or 0)
        if max_chars and len(out) > max_chars:
            out = out[:max_chars].rstrip() + '…'
        return out.strip() or text

    # ---- /learn ----

    async def lesson_action(self, text: str) -> tuple[bool, str]:
        '''Add/view/update/forget lessons and link rules. Never edits the base
        persona prompt. Returns (ok, message).'''
        learning = await self.get_learning()
        lessons = [dict(item) for item in (learning.get('lessons') or [])
                   if isinstance(item, dict)]
        raw = (text or '').strip()
        lowered = raw.casefold()

        def listing() -> str:
            lines = ['Learned lessons:']
            if lessons:
                lines += [f'{i}. {item.get("text")}' for i, item in enumerate(lessons, 1)]
            else:
                lines.append('(none)')
            lines.append(f'Link policy: {learning.get("link_policy", "allow")}')
            if learning.get('allowed_links'):
                lines.append('Allowed links: ' + ', '.join(learning['allowed_links']))
            if learning.get('blocked_links'):
                lines.append('Blocked links: ' + ', '.join(learning['blocked_links']))
            return '\n'.join(lines)

        if not raw or any(phrase in lowered for phrase in (
                'what have you learned', 'show lessons', 'list lessons',
                'view lessons', 'kya seekha')):
            return True, listing()

        if 'forget all' in lowered or 'clear all lessons' in lowered:
            learning['lessons'] = []
            learning['allowed_links'] = []
            learning['blocked_links'] = []
            await self.save_learning(learning)
            return True, 'All lessons and link rules were removed.'

        if 'forget last' in lowered or 'remove last lesson' in lowered:
            if not lessons:
                return False, 'There is no lesson to forget.'
            removed = lessons.pop()
            learning['lessons'] = lessons
            await self.save_learning(learning)
            return True, f'Removed lesson: {removed.get("text")}'

        link_match = re.search(r'(https?://\S+|(?:www\.)?[\w.-]+\.\w{2,}\S*)', raw)
        if link_match:
            url = link_match.group(1).rstrip('.,;:')
            block = bool(re.search(r'\b(block|ban|disallow|remove|no)\b', lowered))
            allow = bool(re.search(r'\b(allow|whitelist|permit)\b', lowered))
            if block and not allow:
                learning.setdefault('blocked_links', [])
                if url not in learning['blocked_links']:
                    learning['blocked_links'].append(url)
                learning['allowed_links'] = [
                    u for u in learning.get('allowed_links', []) if u != url]
                await self.save_learning(learning)
                return True, f'Blocked link: {url}'
            learning.setdefault('allowed_links', [])
            if url not in learning['allowed_links']:
                learning['allowed_links'].append(url)
            learning['blocked_links'] = [
                u for u in learning.get('blocked_links', []) if u != url]
            await self.save_learning(learning)
            return True, f'Allowed link: {url}'

        if re.search(r'\b(no links|block links|links? (are )?not allowed|'
                     r'link(s)? band)\b', lowered):
            learning['link_policy'] = 'block'
            await self.save_learning(learning)
            return True, 'Links are now blocked in replies.'

        if re.search(r'\b(allow links|links? (are )?allowed|link(s)? allowed)\b',
                     lowered):
            learning['link_policy'] = 'allow'
            await self.save_learning(learning)
            return True, 'Links are now allowed in replies.'

        replace = re.match(r'^\s*(?:replace|change)\s+(.+?)\s+with\s+(.+)$',
                           raw, re.IGNORECASE | re.DOTALL)
        if replace:
            old, new = replace.group(1).strip(), replace.group(2).strip()
            for item in lessons:
                if old.casefold() in str(item.get('text', '')).casefold():
                    item['text'] = new
                    item['updated_at'] = _now_iso()
                    learning['lessons'] = lessons
                    await self.save_learning(learning)
                    return True, f'Updated lesson to: {new}'
            lessons.append({'id': secrets.token_hex(4), 'text': new,
                            'created_at': _now_iso()})
            learning['lessons'] = lessons
            await self.save_learning(learning)
            return True, f'Lesson not found, added instead: {new}'

        delete = re.match(r'^\s*(?:forget|delete|remove|unlearn)\b\s*:?\s*(.+)$',
                          raw, re.IGNORECASE | re.DOTALL)
        if delete:
            needle = delete.group(1).strip().casefold()
            kept = [item for item in lessons
                    if needle not in str(item.get('text', '')).casefold()]
            if len(kept) == len(lessons):
                return False, f'No lesson matched: {delete.group(1).strip()}'
            learning['lessons'] = kept
            await self.save_learning(learning)
            return True, f'Removed {len(lessons) - len(kept)} matching lesson(s).'

        lessons.append({'id': secrets.token_hex(4), 'text': raw[:1000],
                        'created_at': _now_iso()})
        learning['lessons'] = lessons[-200:]
        await self.save_learning(learning)
        return True, f'Learned: {raw[:200]}'


def _limit_emojis(text: str, limit: int) -> str:
    '''Keep at most `limit` emoji clusters; never touches newlines or words.'''
    emoji = re.compile(
        r'(?:[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF]'
        r'(?:\uFE0F|\u200D[\U0001F000-\U0001FAFF])*|[0-9#*]\uFE0F?\u20E3)')
    matches = list(emoji.finditer(text))
    if len(matches) <= limit:
        return text
    parts, cursor = [], 0
    for index, match in enumerate(matches):
        parts.append(text[cursor:match.start()])
        if index < limit:
            parts.append(match.group(0))
        cursor = match.end()
    parts.append(text[cursor:])
    return ''.join(parts)
