'''
Automatic recursive learning from conversations.

ChatManager queues every finished turn (user message + bot reply, private
and group) via ``collect``. Periodically — and on demand from the dashboard
Learning tab — the service asks the model to extract durable, short lessons
from recent turns, dedupes them against what is already stored, appends the
new ones, and consolidates (merge + shorten) the whole list whenever it
grows past the threshold. Lessons live in the existing PersonaStore store,
so the dashboard and /learn command keep working unchanged; the persona
prompt itself is not modified here beyond the lessons it already includes.
'''

from __future__ import annotations

import asyncio
import json
import re
import secrets
from collections import deque
from datetime import datetime, timezone

from sirchatalot.logging_setup import get_logger

logger = get_logger('learning_loop')

MAX_LESSON_CHARS = 160
CONSOLIDATE_AT = 80
CONSOLIDATED_MAX = 60
HARD_CAP = 120
BUFFER_MAX = 300

EXTRACT_INSTRUCTION = (
    'Extract durable learnings from the conversation turns below. Return only a '
    'JSON array of short strings (max 5, each at most 140 characters). Include '
    'only lasting facts, user preferences, corrections, decisions, company or '
    'project details, and recurring instructions worth remembering in future '
    'chats. Ignore greetings, small talk, one-off questions and anything already '
    'obvious. If nothing is worth remembering, return [].')

CONSOLIDATE_INSTRUCTION = (
    'Merge the numbered lessons below into a shorter deduplicated list. Return '
    'only a JSON array of strings (max 60, each at most 140 characters), keeping '
    'every distinct meaning and dropping repetitions. Shorten wording without '
    'losing meaning.')


def _clean(candidate) -> str | None:
    if not isinstance(candidate, str):
        return None
    text = re.sub(r'\s+', ' ', candidate).strip()
    if len(text) < 8:
        return None
    if len(text) > MAX_LESSON_CHARS:
        cut = text[:MAX_LESSON_CHARS - 1].rsplit(' ', 1)[0]
        text = (cut if len(cut) >= 20 else text[:MAX_LESSON_CHARS - 1]) + '…'
    return text


def _tokens(text: str) -> set:
    return set(re.findall(r'[a-z0-9]+', text.casefold()))


def _similar(left: str, right: str) -> bool:
    a, b = _tokens(left), _tokens(right)
    if not a or not b:
        return False
    if a == b:
        return True
    union = a | b
    return len(a & b) / len(union) >= 0.8


def _lesson_texts(lessons) -> list:
    return [str(item.get('text') or '') for item in (lessons or [])
            if isinstance(item, dict) and str(item.get('text') or '').strip()]


def _parse_string_list(raw) -> list:
    if isinstance(raw, list):
        text = ''.join(str(part.get('text') or '') if isinstance(part, dict)
                       else str(part) for part in raw)
    else:
        text = str(raw or '')
    text = text.strip()
    if text.startswith('```'):
        text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text, flags=re.IGNORECASE).strip()
    parsed = None
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        start = text.find('[')
        if start >= 0:
            try:
                parsed, _ = json.JSONDecoder().raw_decode(text[start:])
            except (json.JSONDecodeError, ValueError):
                parsed = None
    if isinstance(parsed, dict):
        for value in parsed.values():
            if isinstance(value, list):
                parsed = value
                break
    if not isinstance(parsed, list):
        return []
    return [item for item in parsed if isinstance(item, str)]


class LearningService:
    '''Queue chat turns, extract short lessons, keep the list consolidated.'''

    def __init__(self, persona, engine):
        self.persona = persona
        self.engine = engine
        self._buffer: deque = deque()
        self._task = None
        self._lock = asyncio.Lock()

    # ---- collection (called synchronously from ChatManager) ----

    def collect(self, user_id, user_text, reply_text, scope=None) -> None:
        user = str(user_text or '').strip()
        reply = str(reply_text or '').strip()
        if not user or not reply:
            return
        if len(user) < 8 and len(reply) < 20:
            return
        kind = 'group' if str(scope or '').startswith('group') else 'private'
        self._buffer.append({
            'user_id': int(user_id), 'user': user[:1000],
            'reply': reply[:1500], 'scope': kind,
            'ts': datetime.now(timezone.utc).isoformat(),
        })
        while len(self._buffer) > BUFFER_MAX:
            self._buffer.popleft()

    @property
    def pending(self) -> int:
        return len(self._buffer)

    # ---- model calls ----

    async def _ask(self, instruction: str, content: str, max_tokens: int) -> list:
        result = await self.engine.complete([
            {'role': 'system', 'content': instruction},
            {'role': 'user', 'content': content},
        ], max_tokens=max_tokens)
        return _parse_string_list(result.message.get('content') or '')

    async def _record_history(self, learned: list, consolidated: bool,
                              turns: int) -> None:
        '''Append-only record of what was learned; editing or consolidating
        the live lessons never rewrites this history.'''
        try:
            await self.persona.db.collection('learning_history').insert_one({
                'ts': datetime.now(timezone.utc),
                'learned': learned, 'count': len(learned),
                'consolidated': bool(consolidated), 'turns': turns,
            })
        except Exception:
            logger.debug('Could not record learning history', exc_info=True)

    async def _consolidate(self, lessons: list) -> list:
        numbered = '\n'.join(f'{i + 1}. {text}'
                             for i, text in enumerate(_lesson_texts(lessons)))
        if not numbered:
            return lessons
        try:
            candidates = await self._ask(CONSOLIDATE_INSTRUCTION, numbered, 1500)
        except Exception as exc:
            logger.warning('Lesson consolidation failed, keeping list: %s', exc)
            return lessons
        cleaned, seen = [], []
        for candidate in candidates:
            text = _clean(candidate)
            if text and text not in seen:
                seen.append(text)
                cleaned.append({
                    'id': secrets.token_hex(4), 'text': text, 'source': 'auto',
                    'created_at': datetime.now(timezone.utc).isoformat(),
                })
            if len(cleaned) >= CONSOLIDATED_MAX:
                break
        return cleaned or lessons

    # ---- one extraction pass ----

    async def run_once(self, max_turns: int = 20) -> int:
        if not self._buffer or self.engine is None or self.persona is None:
            return 0
        async with self._lock:
            current = await self.persona.get_learning()
            if not current.get('auto_learn', True):
                self._buffer.clear()
                return 0
            turns = []
            while self._buffer and len(turns) < max_turns:
                turns.append(self._buffer.popleft())
            transcript = '\n'.join(
                f"[{t['scope']}] User: {t['user']}\nAssistant: {t['reply']}"
                for t in turns)
            try:
                candidates = await self._ask(
                    EXTRACT_INSTRUCTION, transcript, 600)
            except Exception as exc:
                logger.warning('Learning extraction failed, turns requeued: %s', exc)
                for turn in reversed(turns):
                    self._buffer.appendleft(turn)
                while len(self._buffer) > BUFFER_MAX:
                    self._buffer.pop()
                return 0
            learning = await self.persona.get_learning()
            existing = _lesson_texts(learning.get('lessons'))
            fresh = []
            for candidate in candidates:
                text = _clean(candidate)
                if not text:
                    continue
                if any(_similar(text, known) for known in existing + fresh):
                    continue
                fresh.append(text)
            if not fresh:
                return 0
            now = datetime.now(timezone.utc).isoformat()
            lessons = [dict(item) for item in (learning.get('lessons') or [])
                       if isinstance(item, dict)]
            lessons += [{'id': secrets.token_hex(4), 'text': text,
                         'source': 'auto', 'created_at': now} for text in fresh]
            consolidated = len(lessons) > CONSOLIDATE_AT
            if consolidated:
                lessons = await self._consolidate(lessons)
            lessons = lessons[-HARD_CAP:]
            await self.persona.save_learning({**learning, 'lessons': lessons})
            await self._record_history(fresh, consolidated, len(turns))
            logger.info('Auto-learning added %d lesson(s), %d total',
                        len(fresh), len(lessons))
            return len(fresh)

    # ---- background loop (started from the app like the scheduler) ----

    def start(self):
        if self._task is None:
            self._task = asyncio.create_task(self._loop())

    async def stop(self):
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _loop(self):
        while True:
            await asyncio.sleep(15)
            try:
                if self.pending >= 5:
                    await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug('Learning loop tick failed', exc_info=True)
