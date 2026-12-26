'''
Group records, per-group settings and moderation.

Group state lives in MongoDB (``groups`` collection) with a global defaults
document in the shared settings collection. Group settings only override the
global defaults; nothing is stored on the local filesystem.
'''

from __future__ import annotations

import re
from datetime import datetime, timezone

from sirchatalot.db import Database
from sirchatalot.logging_setup import get_logger

logger = get_logger('groups')

GROUP_DEFAULTS_KEY = 'group_defaults'
OWNERS_KEY = 'group_owners'

# Built-in moderation value lists. These are the defaults for the editable
# abuse_words / fraud_phrases group settings: the dashboard textareas are
# prefilled with them, so what is shown there is exactly what is checked.
BUILTIN_ABUSE_WORDS = [
    'fuck', 'fucking', 'fucker', 'bitch', 'bastard', 'asshole', 'dickhead',
    'madarchod', 'madarchood', 'maderchod', 'bhosdi', 'bhosdike', 'bhosda',
    'bhosde', 'bhenchod', 'behenchod', 'bhenchodo', 'behenchodo', 'chutiya',
    'chutiye', 'chutiyon', 'chutiyapa', 'randi', 'harami', 'haramkhor',
    'kamina', 'kamine', 'gandu', 'gand', 'saala', 'sala', 'kutta', 'kutte',
    'lund', 'lavde', 'loda',
]
BUILTIN_FRAUD_PHRASES = [
    'scam', 'fraud', 'fraudster', 'scammer', 'ponzi', 'pyramid scheme',
    'fake investment', 'guaranteed return', 'guaranteed profit',
    'guaranteed income', 'guaranteed earning', 'guaranteed paisa',
    'risk-free', 'risk free', 'double your money', '100% sure',
    '100% guaranteed', '100% profit', '100% return', 'no loss',
    'pakka profit', 'pakka return', 'pakka paise', 'pakka income',
    'fixed daily return', 'fixed daily profit', 'fixed daily income',
]

# The exact settings keys requested for group management.
DEFAULT_GROUP_SETTINGS = {
    'group_mode': 'mentions',       # all | mentions | all_except_admins
    'bot_muted': False,
    'links_allowed': True,
    'link_removal': True,
    'abuse_removal': True,
    'fraud_removal': True,
    'bot_removal': True,
    'blocked_keywords': [],
    'abuse_words': list(BUILTIN_ABUSE_WORDS),
    'fraud_phrases': list(BUILTIN_FRAUD_PHRASES),
    'blocked_links': [],
    'allowed_links': [],
    'flood_enabled': False,
    'flood_limit': 8,
    'flood_window_seconds': 10,
    'name': '',
    'join_link': '',
    'welcome_message': '',
    'goodbye_message': '',
    'notes': '',
}

BOOLEAN_KEYS = {
    'bot_muted', 'links_allowed', 'link_removal', 'abuse_removal',
    'fraud_removal', 'bot_removal', 'flood_enabled',
}
TEXT_KEYS = {
    'name', 'join_link', 'welcome_message', 'goodbye_message', 'notes',
}
LIST_KEYS = {'blocked_keywords', 'abuse_words', 'fraud_phrases',
             'blocked_links', 'allowed_links'}
INT_KEYS = {
    'flood_limit': (1, 100),
    'flood_window_seconds': (1, 300),
}

LINK_RE = re.compile(
    r'(?:https?://|www\.)[^\s<>]+|(?:t\.me|telegram\.me)/[^\s<>]+|'
    r'\b[a-z0-9][a-z0-9.-]*\.[a-z]{2,}/[^\s<>]+|'
    r'\b[a-z0-9][a-z0-9.-]*\.(?:com|net|org|online|in|io|co|app|me|xyz|site|'
    r'info|biz|tech|dev|ai|ml|gg|tv|cc|ws|name|pro|mobi|store|shop|blog|'
    r'news|media|live|world|global|network|systems|solutions|services|'
    r'group|community|team|company|agency|studio|labs|digital|cloud|'
    r'host|space|zone|center|hub|link|click|url|site|page|web|org|ly)'
    r'(?:/[^\s<>]*)?',
    re.IGNORECASE,
)


def _link_key(value) -> str:
    '''Normalize a link/entry for comparison: drop scheme and www.'''
    text = str(value or '').strip().casefold()
    text = re.sub(r'^https?://', '', text)
    text = re.sub(r'^www\.', '', text)
    return text.rstrip('.,;:!?)\'"/')


def _link_matches(entry_key: str, link_key: str) -> bool:
    if not entry_key or not link_key:
        return False
    return link_key == entry_key or link_key.startswith(entry_key + '/')


THREAT_RE = re.compile(
    r'\b(i will kill|kill you|i\'ll kill|maar dunga|maar dalunga|'
    r'jaan se maar|tujhe maar|gala ghont|destroy you|hurt you)\b',
    re.IGNORECASE,
)

PLACEHOLDER_RE = re.compile(r'\{(name|group|bot|join_link)\}')


def _now():
    return datetime.now(timezone.utc)


def _as_bool(value, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    text = str(value).strip().casefold()
    if text in ('1', 'true', 'on', 'yes', 'enabled', 'enable'):
        return True
    if text in ('0', 'false', 'off', 'no', 'disabled', 'disable'):
        return False
    return default


def _as_int(value, default: int, low: int, high: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, number))


def _as_list(value) -> list:
    if isinstance(value, str):
        parts = re.split(r'[\s,]+', value)
    elif isinstance(value, (list, tuple)):
        parts = [str(item) for item in value]
    else:
        return []
    out = []
    for part in parts:
        cleaned = part.strip()[:100]
        if cleaned and cleaned not in out:
            out.append(cleaned)
        if len(out) >= 100:
            break
    return out


def _overrides(raw: dict | None, defaults: dict) -> dict:
    '''Only the keys whose normalized value differs from the global defaults.

    Group records store overrides, not snapshots: effective settings are
    ``normalize_settings(overrides, defaults)``, so changing a global default
    propagates to every group that has not pinned that key. A legacy full
    snapshot rebase itself on the next save through this function.
    '''
    out = {}
    for key, value in (raw or {}).items():
        if key in BOOLEAN_KEYS:
            normalized = _as_bool(value, bool(defaults.get(key)))
        elif key in TEXT_KEYS:
            normalized = str(value or '')[:4000]
        elif key in LIST_KEYS:
            normalized = _as_list(value)
        elif key in INT_KEYS:
            low, high = INT_KEYS[key]
            normalized = _as_int(value, int(defaults.get(key, low)), low, high)
        elif key == 'group_mode':
            mode = str(value or '').strip().casefold()
            normalized = mode if mode in ('all', 'mentions', 'all_except_admins') else defaults.get(key)
        else:
            continue
        if normalized != defaults.get(key):
            out[key] = normalized
    return out


def normalize_settings(raw: dict | None,
                        base: dict | None = None) -> dict:
    '''Coerce a partial settings document into the supported shape.'''
    out = dict(base or DEFAULT_GROUP_SETTINGS)
    for key, value in (raw or {}).items():
        if key in BOOLEAN_KEYS:
            out[key] = _as_bool(value, bool(out.get(key)))
        elif key in TEXT_KEYS:
            out[key] = str(value or '')[:4000]
        elif key in LIST_KEYS:
            out[key] = _as_list(value)
        elif key in INT_KEYS:
            low, high = INT_KEYS[key]
            out[key] = _as_int(value, int(out.get(key, low)), low, high)
        elif key == 'group_mode':
            mode = str(value or '').strip().casefold()
            out[key] = mode if mode in ('all', 'mentions', 'all_except_admins') else out[key]
    return out


class GroupStore:
    def __init__(self, db: Database):
        self.db = db
        self._flood_messages: dict[tuple, list[float]] = {}

    # ---- global defaults ----

    async def global_settings(self) -> dict:
        return normalize_settings(await self.db.get_setting(GROUP_DEFAULTS_KEY))

    async def save_global_settings(self, data: dict) -> dict:
        merged = normalize_settings(data, await self.global_settings())
        await self.db.set_setting(GROUP_DEFAULTS_KEY, merged)
        return merged

    # ---- group records ----

    async def ensure_group(self, chat_id: int | str, title: str | None = None) -> dict:
        record = await self.db.get_group(chat_id)
        if record is None:
            # New groups store no settings snapshot: they inherit the global
            # defaults until an operator pins a group-specific override.
            await self.db.save_group(chat_id, {
                'title': title or '',
                'settings': {},
                'business': {},
                'owner_ids': [],
                'status': 'active',
            })
            return await self.db.get_group(chat_id) or {}
        if title and title != record.get('title'):
            await self.db.save_group(chat_id, {'title': title})
            record['title'] = title
        if record.get('status') == 'left' and not record.get('migrated_to'):
            # Any live activity from the group proves the bot is back inside.
            # A migrated legacy record never reactivates; its old chat id is
            # dead and the supergroup record is the active one.
            await self.db.save_group(
                chat_id, {'status': 'active', 'left_at': None})
            record['status'] = 'active'
        return record

    async def get_group(self, chat_id: int | str) -> dict | None:
        return await self.db.get_group(chat_id)

    async def migrate_group(self, old_chat_id: int | str, new_chat_id: int | str, *,
                            title: str = '') -> dict:
        '''Consolidate a basic group upgraded to a supergroup on Telegram.

        Telegram changes the chat id on upgrade (``ChatMigrated``). The old
        record is kept for history/settings but marked ``left`` with
        ``migrated_to`` pointing at the new chat id, so it drops out of every
        active-groups list and broadcast picker. Settings, owners, members and
        the title carry over to the new supergroup record.
        '''
        old_id, new_id = str(old_chat_id), str(new_chat_id)
        if not new_id or old_id == new_id:
            return await self.ensure_group(new_id or old_id, title or None)
        old = await self.get_group(old_id) or {}
        current = await self.get_group(new_id) or {}
        now = _now()

        def _merge_ids(old_value, new_value) -> list[int]:
            merged: list[int] = []
            seen: set[int] = set()
            for value in list(old_value or []) + list(new_value or []):
                try:
                    item = int(value)
                except (TypeError, ValueError):
                    continue
                if item not in seen:
                    seen.add(item)
                    merged.append(item)
            return merged

        owners = _merge_ids(old.get('owner_ids'), current.get('owner_ids'))
        members = _merge_ids(old.get('member_ids'), current.get('member_ids'))
        merged_settings = {
            **(old.get('settings') or {}),
            **(current.get('settings') or {}),
        }
        merged_business = {
            **(old.get('business') or {}),
            **(current.get('business') or {}),
        }
        chosen_title = title or old.get('title') or current.get('title') or ''
        fields: dict = {
            'status': 'active',
            'left_at': None,
            'last_checked_at': now,
        }
        if chosen_title:
            fields['title'] = chosen_title
        if merged_settings:
            fields['settings'] = merged_settings
        if merged_business:
            fields['business'] = merged_business
        if owners:
            fields['owner_ids'] = sorted(owners)
        if members:
            fields['member_ids'] = members[-1000:]
        member_status = (current.get('bot_member_status')
                         or old.get('bot_member_status') or '')
        if member_status:
            fields['bot_member_status'] = member_status
        await self.db.save_group(new_id, fields)
        if old:
            await self.db.save_group(old_id, {
                'status': 'left',
                'left_at': now,
                'last_checked_at': now,
                'bot_member_status': 'left',
                'migrated_to': new_id,
            })
        return await self.db.get_group(new_id) or {}

    async def list_groups(self, active_only: bool = False) -> list[dict]:
        records = await self.db.list_groups()
        if active_only:
            records = [r for r in records if r.get('status') != 'left']
        return records

    async def effective_settings(self, chat_id: int | str | None) -> dict:
        defaults = await self.global_settings()
        if chat_id is None:
            return defaults
        record = await self.get_group(chat_id)
        if not record:
            return defaults
        return normalize_settings(record.get('settings'), defaults)

    async def update_settings(self, chat_id: int | str, data: dict) -> dict:
        record = await self.ensure_group(chat_id)
        defaults = await self.global_settings()
        merged_raw = {**(record.get('settings') or {}), **(data or {})}
        overrides = _overrides(merged_raw, defaults)
        merged = normalize_settings(overrides, defaults)
        fields = {'settings': overrides}
        # Keep the business view in sync with the editable business fields.
        business = dict(record.get('business') or {})
        changed = False
        for key in ('name', 'join_link', 'notes', 'welcome_message',
                    'goodbye_message'):
            if business.get(key) != merged.get(key):
                business[key] = merged.get(key)
                changed = True
        if changed:
            fields['business'] = business
        await self.db.save_group(chat_id, fields)
        return merged

    async def set_setting(self, chat_id: int | str, key: str, value) -> bool:
        if key not in DEFAULT_GROUP_SETTINGS:
            return False
        record = await self.ensure_group(chat_id)
        defaults = await self.global_settings()
        raw = dict(record.get('settings') or {})
        raw[key] = value
        overrides = _overrides(raw, defaults)
        merged = normalize_settings(overrides, defaults)
        fields = {'settings': overrides}
        if key in ('name', 'join_link', 'notes', 'welcome_message'):
            business = dict(record.get('business') or {})
            business[key] = merged[key]
            fields['business'] = business
        await self.db.save_group(chat_id, fields)
        return True

    async def update_business(self, chat_id: int | str, data: dict) -> dict:
        record = await self.ensure_group(chat_id)
        business = dict(record.get('business') or {})
        for key, value in (data or {}).items():
            if key in ('name', 'join_link', 'notes', 'welcome_message',
                       'goodbye_message'):
                business[key] = str(value or '')[:4000]
        await self.db.save_group(chat_id, {'business': business})
        return business

    # ---- ownership / registration ----

    async def global_owners(self) -> dict:
        data = await self.db.get_setting(OWNERS_KEY)
        return data if isinstance(data, dict) else {}

    async def add_global_owner(self, user_id: int, *,
                               invited_by: int | None = None,
                               username: str = '') -> dict:
        owners = await self.global_owners()
        owners[str(int(user_id))] = {
            'user_id': int(user_id),
            'username': username,
            'invited_by': invited_by,
            'status': 'accepted',
            'accepted_at': _now().isoformat(),
        }
        await self.db.set_setting(OWNERS_KEY, owners)
        return owners[str(int(user_id))]

    async def remove_global_owner(self, user_id: int) -> bool:
        owners = await self.global_owners()
        if str(int(user_id)) not in owners:
            return False
        owners.pop(str(int(user_id)), None)
        await self.db.set_setting(OWNERS_KEY, owners)
        return True

    async def is_global_owner(self, user_id: int) -> bool:
        return str(int(user_id)) in await self.global_owners()

    async def add_owner(self, chat_id: int | str, user_id: int) -> list[int]:
        record = await self.ensure_group(chat_id)
        owners = {int(x) for x in (record.get('owner_ids') or [])}
        owners.add(int(user_id))
        await self.db.save_group(chat_id, {'owner_ids': sorted(owners)})
        return sorted(owners)

    async def remove_owner(self, chat_id: int | str, user_id: int) -> list[int]:
        record = await self.ensure_group(chat_id)
        owners = {int(x) for x in (record.get('owner_ids') or [])}
        owners.discard(int(user_id))
        await self.db.save_group(chat_id, {'owner_ids': sorted(owners)})
        return sorted(owners)

    async def owner_group_ids(self, user_id: int) -> list[str]:
        out = []
        for record in await self.list_groups(active_only=True):
            if int(user_id) in {int(x) for x in (record.get('owner_ids') or [])}:
                out.append(str(record.get('chat_id') or record.get('_id')))
        return out

    async def is_owner(self, user_id: int, chat_id: int | str | None = None) -> bool:
        if chat_id is not None:
            record = await self.get_group(chat_id)
            return bool(record) and int(user_id) in {
                int(x) for x in (record.get('owner_ids') or [])}
        return bool(await self.owner_group_ids(user_id))

    async def visible_group_ids(self, user_id: int,
                                master_id: int | None = None) -> list[str]:
        if master_id is not None and int(user_id) == int(master_id):
            return [str(r.get('chat_id') or r.get('_id'))
                    for r in await self.list_groups(active_only=True)]
        return await self.owner_group_ids(user_id)

    async def register(self, chat_id: int | str, *, title: str = '',
                       owner_id: int | None = None,
                       verified: bool = False) -> dict:
        await self.ensure_group(chat_id, title)
        fields = {'title': title or '', 'status': 'verified' if verified else 'pending',
                  'registered_at': _now()}
        if owner_id is not None:
            record = await self.get_group(chat_id) or {}
            owners = {int(x) for x in (record.get('owner_ids') or [])}
            owners.add(int(owner_id))
            fields['owner_ids'] = sorted(owners)
        await self.db.save_group(chat_id, fields)
        return await self.get_group(chat_id) or {}

    async def verify(self, chat_id: int | str) -> bool:
        record = await self.get_group(chat_id)
        if not record:
            return False
        await self.db.save_group(chat_id, {'status': 'verified'})
        return True

    async def mark_membership(self, chat_id: int | str, present: bool, *,
                              title: str = '',
                              member_status: str = '') -> dict:
        '''Record one live membership check against Telegram.

        Present groups keep their operator status (verified/pending/active)
        unless they were previously marked left, in which case they become
        active again. Absent groups become ``left``: the record, settings
        and history are kept, but the group drops out of every
        connected-groups list until the bot rejoins (which reactivates it).
        '''
        record = await self.ensure_group(chat_id, title or None)
        now = _now()
        if present and record.get('migrated_to'):
            # A stale membership check on a legacy chat id must never
            # resurrect it; keep the old record hidden and make sure the
            # supergroup target stays active.
            target = str(record['migrated_to'])
            record = await self.migrate_group(
                chat_id, target, title=title or record.get('title') or '')
            return await self.db.get_group(str(chat_id)) or record
        fields: dict = {'last_checked_at': now}
        if member_status:
            fields['bot_member_status'] = member_status
        if present:
            if record.get('status') in ('left', None, ''):
                fields['status'] = 'active'
            fields['left_at'] = None
        else:
            fields['status'] = 'left'
            fields['left_at'] = now
        await self.db.save_group(chat_id, fields)
        return await self.db.get_group(chat_id) or {}

    # ---- members / whitelist / warnings ----

    async def add_member(self, chat_id: int | str, user_id: int) -> bool:
        '''Remember a user seen in the group (member info for the dashboard).'''
        record = await self.get_group(chat_id)
        if not record:
            return False
        members = [int(x) for x in (record.get('member_ids') or [])]
        uid = int(user_id)
        if uid in members:
            return False
        members = (members + [uid])[-1000:]
        await self.db.save_group(chat_id, {'member_ids': members})
        return True

    async def remove_member(self, chat_id: int | str, user_id: int) -> bool:
        '''Forget a user who left/was kicked from the group.'''
        record = await self.get_group(chat_id)
        if not record:
            return False
        members = [int(x) for x in (record.get('member_ids') or [])]
        uid = int(user_id)
        if uid not in members:
            return False
        members = [m for m in members if m != uid]
        await self.db.save_group(chat_id, {'member_ids': members})
        return True

    async def set_whitelisted(self, chat_id: int | str, user_id: int,
                              enabled: bool) -> list[int]:
        record = await self.ensure_group(chat_id)
        ids = {int(x) for x in (record.get('whitelist_ids') or [])}
        if enabled:
            ids.add(int(user_id))
        else:
            ids.discard(int(user_id))
        await self.db.save_group(chat_id, {'whitelist_ids': sorted(ids)})
        return sorted(ids)

    async def is_whitelisted(self, chat_id: int | str, user_id: int) -> bool:
        record = await self.get_group(chat_id)
        return bool(record) and int(user_id) in {
            int(x) for x in (record.get('whitelist_ids') or [])}

    async def warning_count(self, user_id: int) -> int:
        return await self.db.collection('moderation_log').count_documents(
            {'user_id': int(user_id), 'flagged': 'warning'})

    # ---- flood protection ----

    def flood_exceeded(self, chat_id: int | str, user_id: int, settings: dict,
                       now: float | None = None) -> bool:
        '''True when the user sent more than the limit inside the window.'''
        if not settings.get('flood_enabled'):
            return False
        import time
        moment = time.time() if now is None else float(now)
        window = _as_int(settings.get('flood_window_seconds'), 10, 1, 300)
        limit = _as_int(settings.get('flood_limit'), 8, 1, 100)
        key = (str(chat_id), int(user_id))
        stamps = [t for t in self._flood_messages.get(key, []) if t > moment - window]
        stamps.append(moment)
        self._flood_messages[key] = stamps
        return len(stamps) > limit

    # ---- rendering / moderation ----

    async def render_welcome(self, chat_id: int | str, *, name: str = '',
                             bot_name: str = '', goodbye: bool = False,
                             user_id: int | None = None) -> str:
        settings = await self.effective_settings(chat_id)
        record = await self.get_group(chat_id) or {}
        group_name = (settings.get('name') or record.get('title') or 'the group')
        key = 'goodbye_message' if goodbye else 'welcome_message'
        template = settings.get(key) or ''
        if not template:
            return ''
        if user_id:
            # Link form: {name} becomes a clickable mention of the user
            # (send the result with parse_mode='HTML'). The rest of the
            # template is escaped so operator text cannot break markup.
            import html as _html
            display = name or f'User {user_id}'
            mention = (f'<a href="tg://user?id={int(user_id)}">'
                       f'{_html.escape(display)}</a>')
            values = {'name': mention, 'group': _html.escape(group_name),
                      'bot': _html.escape(bot_name or 'the bot'),
                      'join_link': _html.escape(settings.get('join_link') or '')}
            return PLACEHOLDER_RE.sub(
                lambda m: values[m.group(1)], _html.escape(template))
        return (PLACEHOLDER_RE.sub(
            lambda m: {'name': name or 'there', 'group': group_name,
                       'bot': bot_name or 'the bot',
                       'join_link': settings.get('join_link') or ''}[m.group(1)], template))

    @staticmethod
    def moderate(text: str, settings: dict, *, is_admin: bool = False,
                 sender_is_bot: bool = False, is_self: bool = False,
                 allowed_links: list[str] | None = None,
                 blocked_links: list[str] | None = None) -> list[dict]:
        '''Return moderation actions for one message. Admins are exempt.'''
        if is_admin:
            return []
        # Bot removal applies even when the message carries no text at all
        # (voice/video/document posts), so it must precede the empty check.
        if sender_is_bot and not is_self and settings.get('bot_removal'):
            return [{'action': 'delete', 'reason': 'bot message'}]
        if not text:
            return []
        actions: list[dict] = []

        links = [m.group(0).rstrip('.,;:!?)\'"]') for m in LINK_RE.finditer(text)]
        if links:
            # Group-settings lists (Group defaults) merge with the global
            # learning allowed/blocked lists.
            allowed = [_link_key(x) for x in
                       list(settings.get('allowed_links') or [])
                       + list(allowed_links or [])]
            blocked = [_link_key(x) for x in
                       list(settings.get('blocked_links') or [])
                       + list(blocked_links or [])]
            bad = []
            for link in links:
                low = _link_key(link)
                if any(_link_matches(entry, low) for entry in blocked):
                    bad.append(link)
                elif any(_link_matches(entry, low) for entry in allowed):
                    continue
                elif not settings.get('links_allowed', True):
                    bad.append(link)
            if bad and settings.get('link_removal'):
                actions.append({'action': 'delete', 'reason': 'disallowed link',
                                'matches': bad})

        lowered_text = text.casefold()

        def _listed(entries) -> bool:
            return any(str(entry).strip().casefold() in lowered_text
                       for entry in (entries or [])
                       if str(entry).strip())

        # The editable settings lists are the source of truth: effective
        # settings always carry them (built-ins via the defaults), so what
        # the operator sees/edits in the dashboard is exactly what matches.
        abuse_entries = settings.get('abuse_words')
        if abuse_entries is None:
            abuse_entries = BUILTIN_ABUSE_WORDS
        fraud_entries = settings.get('fraud_phrases')
        if fraud_entries is None:
            fraud_entries = BUILTIN_FRAUD_PHRASES
        if settings.get('abuse_removal') and _listed(abuse_entries):
            actions.append({'action': 'delete', 'reason': 'abuse'})
        if settings.get('fraud_removal') and _listed(fraud_entries):
            actions.append({'action': 'delete', 'reason': 'fraud claim'})
        if THREAT_RE.search(text):
            actions.append({'action': 'delete', 'reason': 'threat'})
        lowered = text.casefold()
        hits = [kw for kw in (settings.get('blocked_keywords') or [])
                if str(kw).strip() and str(kw).casefold() in lowered]
        if hits:
            actions.append({'action': 'delete', 'reason': 'blocked keyword',
                            'matches': hits})
        return actions

    @staticmethod
    def should_reply(text: str, settings: dict, *, is_reply_to_bot: bool = False,
                     mentioned: bool = False, is_bot: bool = False,
                     is_sticker: bool = False, behaviour: dict | None = None,
                     is_admin: bool = False) -> bool:
        '''Decide whether the bot should answer a group message.

        Modes: 'all' answers everyone, 'mentions' only mentions/replies
        to the bot, 'all_except_admins' answers every (non-admin) member
        but never group admins/creators.'''
        behaviour = behaviour or {}
        if settings.get('bot_muted'):
            return False
        if is_bot and behaviour.get('ignore_bots', False):
            return False
        if is_sticker and behaviour.get('ignore_stickers', True):
            return False
        stripped = (text or '').strip()
        if not stripped:
            return False
        # A message explicitly addressed to the bot (mention or reply)
        # always gets an answer: the ack/ending/link-only suppressions
        # below exist for ambient chatter the bot was not asked about,
        # and dropping "@bot ok" or a reply-to-bot containing only a
        # link made the bot look dead in groups.
        addressed = bool(mentioned or is_reply_to_bot)
        # all_except_admins is strict: admins get no answer at all in this
        # mode, even when they mention/reply to the bot (admin commands in
        # the group still work — they are separate handlers).
        _mode_pre = settings.get('group_mode') or behaviour.get('reply_mode', 'mentions')
        if _mode_pre == 'all_except_admins' and is_admin:
            return False
        if addressed:
            return True
        lowered = stripped.casefold().strip(' .!?')
        if behaviour.get('ignore_acknowledgements', True) and lowered in {
                str(x).casefold() for x in behaviour.get('acknowledgements', [])}:
            return False
        if behaviour.get('ignore_endings', True) and lowered in {
                str(x).casefold() for x in behaviour.get('endings', [])}:
            return False
        if behaviour.get('ignore_link_only', True) and LINK_RE.fullmatch(stripped):
            return False
        mode = settings.get('group_mode') or behaviour.get('reply_mode', 'mentions')
        if mode == 'all':
            return True
        if mode == 'all_except_admins':
            return not is_admin
        return False
