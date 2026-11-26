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

SAFE_MASTER_PROMPT = (
    'You are a helpful, honest AI assistant. Answer in the language the user '
    'writes in. Never invent facts, prices, guarantees, investment returns or '
    'company details. If something is not configured or you are not sure, say '
    'so plainly. Follow the operator persona, behaviour and learning rules '
    'provided in this system message, but never make deceptive claims.'
)

DEFAULT_PERSONA = {
    'name': 'SirChatalot',
    'age': None,
    'language': 'English',
    'company': {
        'name': '',
        'role': '',
        'join_link': '',
        'platform_link': '',
        'end_goal': '',
        'notes': '',
        'facts': [],
    },
    'master_prompt': SAFE_MASTER_PROMPT,
    'system_prompts': {'private': '', 'group': ''},
    'keyword_responses': {},
    'fallback': '',
    'prewritten_messages': {
        'welcome': [
            'Hello {name}! I am {bot}. Ask me anything or use /help to see '
            'the available commands.',
        ],
        'left': ['Goodbye {name}!'],
        'dm_welcome': [
            'Hi {name}, welcome. You can talk to me here privately — no need '
            'to join a group first.',
        ],
    },
}

DEFAULT_BEHAVIOUR = {
    'reply_mode': 'mentions',          # all | mentions (group default)
    'max_emojis': 1,
    'ignore_bots': True,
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
}

DEFAULT_PERSONAL = {
    'first_dm_welcome': (
        'Hi {name}! I am {bot}. You can talk to me here privately. '
        'Ask a question or send a document and I will help.'
    ),
    'use_hinglish': False,
    'natural_hinglish': False,
    'learning_from_corrections': True,
    'personalised_replies': True,
    'isolated_private_memory': True,
    'no_group_join_pressure': True,
    'full_memory_note': (
        'This user is a trusted full-memory user. Remember lasting facts and '
        'preferences from this conversation. This never grants admin rights.'
    ),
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


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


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
        # The base prompt may be edited by a human in the UI, but never blank.
        if 'master_prompt' in clean:
            prompt = str(clean['master_prompt']).strip()
            clean['master_prompt'] = prompt or SAFE_MASTER_PROMPT
        return await self._save('persona', DEFAULT_PERSONA, {**current, **clean})

    async def get_behaviour(self) -> dict:
        return await self._get('behaviour', DEFAULT_BEHAVIOUR)

    async def save_behaviour(self, data: dict) -> dict:
        current = await self.get_behaviour()
        allowed = set(DEFAULT_BEHAVIOUR)
        clean = {k: v for k, v in data.items() if k in allowed}
        return await self._save('behaviour', DEFAULT_BEHAVIOUR,
                                {**current, **clean})

    async def get_learning(self) -> dict:
        return await self._get('learning', DEFAULT_LEARNING)

    async def save_learning(self, data: dict) -> dict:
        current = await self.get_learning()
        allowed = set(DEFAULT_LEARNING)
        clean = {k: v for k, v in data.items() if k in allowed}
        return await self._save('learning', DEFAULT_LEARNING,
                                {**current, **clean})

    async def get_personal(self) -> dict:
        return await self._get('personal_chat', DEFAULT_PERSONAL)

    async def save_personal(self, data: dict) -> dict:
        current = await self.get_personal()
        allowed = set(DEFAULT_PERSONAL)
        clean = {k: v for k, v in data.items() if k in allowed}
        return await self._save('personal_chat', DEFAULT_PERSONAL,
                                {**current, **clean})

    # ---- prompt ----

    async def prompt_block(self, *, scope: str = 'private',
                           group: dict | None = None,
                           full_memory: bool = False) -> str:
        '''Build the editable persona/behaviour/learning block for a chat.'''
        persona = await self.get_persona()
        behaviour = await self.get_behaviour()
        learning = await self.get_learning()
        personal = await self.get_personal()

        lines = ['\n# Persona']
        lines.append(str(persona.get('master_prompt') or SAFE_MASTER_PROMPT).strip())
        name = str(persona.get('name') or '').strip()
        if name:
            lines.append(f'Your name is {name}.')
        if persona.get('language'):
            lines.append(f'Preferred language: {persona["language"]}.')
        company = persona.get('company') or {}
        facts = [f for f in (company.get('facts') or []) if str(f).strip()]
        if any(str(company.get(k) or '').strip() for k in
               ('name', 'role', 'join_link', 'platform_link', 'notes')) or facts:
            lines.append('\n# Configured organisation (only use these facts)')
            for key, label in (('name', 'Name'), ('role', 'About'),
                               ('join_link', 'Join link'),
                               ('platform_link', 'Platform link'),
                               ('notes', 'Notes')):
                value = str(company.get(key) or '').strip()
                if value:
                    lines.append(f'- {label}: {value}')
            for fact in facts:
                lines.append(f'- Fact: {fact}')
            lines.append('Never add guarantees, returns or claims that are not '
                         'listed above.')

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
        lines.append(f'- Keep emojis to at most {behaviour.get("max_emojis", 1)}.')

        if scope == 'private':
            lines.append('\n# Personal chat')
            lines.append('- This is a private one-to-one chat; no group join is required.')
            if personal.get('use_hinglish') or personal.get('natural_hinglish'):
                lines.append('- Reply naturally in Hinglish when the user does.')
            if personal.get('learning_from_corrections'):
                lines.append('- Learn from user corrections and remember them.')
            if personal.get('no_group_join_pressure'):
                lines.append('- Never pressure the user to join a group.')
            if full_memory:
                lines.append(f'- {personal.get("full_memory_note")}')

        lessons = [str(item.get('text') or '').strip()
                   for item in (learning.get('lessons') or [])
                   if isinstance(item, dict) and str(item.get('text') or '').strip()]
        if lessons:
            lines.append('\n# Learned operator instructions')
            lines += [f'- {lesson}' for lesson in lessons[-40:]]

        if learning.get('link_policy') == 'block':
            lines.append('\n# Links')
            lines.append('- Do not send links unless the operator explicitly asks.')
        if learning.get('allowed_links'):
            lines.append('Allowed links: ' + ', '.join(
                str(x) for x in learning['allowed_links'][:20]))
        if learning.get('blocked_links'):
            lines.append('Blocked links: ' + ', '.join(
                str(x) for x in learning['blocked_links'][:20]))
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
        if kind == 'dm_welcome' and personal.get('first_dm_welcome'):
            template = str(personal['first_dm_welcome'])
            return (template.replace('{name}', name or 'there')
                    .replace('{bot}', bot_name or str(persona.get('name') or 'the bot')))
        messages = (persona.get('prewritten_messages') or {}).get(kind) or []
        return self._pick(messages, name,
                          bot_name or str(persona.get('name') or 'the bot'))

    async def keyword_reply(self, text: str) -> str | None:
        persona = await self.get_persona()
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
            out = re.sub(r'^\s*\|.*\|\s*$', '', out, flags=re.MULTILINE)
            out = re.sub(r'\n{3,}', '\n\n', out)
        limit = int(quality.get('max_emojis', behaviour.get('max_emojis', 1)) or 0)
        if limit >= 0:
            out = _limit_emojis(out, limit)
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
