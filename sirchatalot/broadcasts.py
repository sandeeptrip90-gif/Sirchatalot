'''
Dashboard-only broadcast and scheduled-message features.

Both reuse the existing Telegram bot and MongoDB. They are deliberately not
registered as Telegram slash commands — operators drive them from the
dashboard. Every send is verified and logged; failures are reported as
failures instead of being counted as delivered.
'''

from __future__ import annotations

import asyncio
import random
import secrets
from datetime import datetime, timedelta, timezone
from io import BytesIO

from sirchatalot.commands import ROLE_MASTER
from sirchatalot.logging_setup import get_logger

try:
    from telegram.error import ChatMigrated, NetworkError, RetryAfter, TimedOut
except Exception:  # pragma: no cover - telegram is a hard dependency
    class ChatMigrated(Exception):
        def __init__(self, new_chat_id: int = 0):
            super().__init__(f'Group migrated to {new_chat_id}')
            self.new_chat_id = int(new_chat_id or 0)

    class RetryAfter(Exception):
        retry_after = 1

    class NetworkError(Exception):
        pass

    class TimedOut(NetworkError):
        pass

logger = get_logger('broadcasts')

MEDIA_METHODS = {
    'text': 'send_message',
    'photo': 'send_photo',
    'video': 'send_video',
    'document': 'send_document',
}

# Per-call Telegram request timeouts for every broadcast/schedule send.
# PTB defaults (read/write 5s) are far too tight for media uploads on
# slow links (Render free tier): a photo write that takes >5s raises
# TimedOut and the message is lost. 60s write/read comfortably covers
# multi-MB uploads while still failing a genuinely stuck request.
SEND_TIMEOUTS = {
    'connect_timeout': 10.0,
    'read_timeout': 60.0,
    'write_timeout': 60.0,
    'pool_timeout': 10.0,
}

# Small random pause between consecutive GROUP sends so delivery rolls
# out smoothly (human-like pacing, avoids Telegram flood limits). User
# recipients are delivered concurrently instead (see
# BROADCAST_CONCURRENCY): sequential sends to hundreds of users made a
# broadcast take many minutes — each send's latency plus a 0.6-1.8s
# jitter stacked up one target at a time.
BROADCAST_JITTER_MIN_SECONDS = 0.05
BROADCAST_JITTER_MAX_SECONDS = 0.2

# How many user sends run at once. Telegram allows ~30 messages/sec to
# distinct chats for bots and 1/sec per chat; five in-flight sends stay
# well under that (each API call takes a few hundred ms), and the 429
# RetryAfter path in _send_with_retry absorbs any flood answers.
BROADCAST_CONCURRENCY = 5


async def _broadcast_jitter_sleep() -> None:
    await asyncio.sleep(random.uniform(
        BROADCAST_JITTER_MIN_SECONDS, BROADCAST_JITTER_MAX_SECONDS))


class BroadcastService:
    def __init__(self, db, groups, center, bot):
        self.db = db
        self.groups = groups
        self.center = center
        self.bot = bot

    @staticmethod
    def clean_inline_buttons(value, limit: int = 8) -> list[dict]:
        '''Validate operator-supplied inline buttons ([{label, url}]).

        Buttons are URL buttons only: https/http/tg links. Labels are
        trimmed to Telegram's practical length and rows are flattened to
        one button per row (the dashboard composer builds one per row).
        Invalid entries are dropped; duplicates by URL are removed.'''
        if not isinstance(value, (list, tuple)):
            return []
        out, seen = [], set()
        for item in value:
            if isinstance(item, dict):
                label = str(item.get('label') or '').strip()
                url = str(item.get('url') or '').strip()
            else:
                label, url = str(item or '').strip(), ''
                if '|' in label:
                    label, url = (p.strip() for p in label.split('|', 1))
            if not label or not url:
                continue
            low = url.casefold()
            if not (low.startswith(('https://', 'http://', 'tg://'))):
                continue
            if any(ch.isspace() for ch in url):
                continue
            if low in seen:
                continue
            seen.add(low)
            out.append({'label': label[:64], 'url': url[:1024]})
            if len(out) >= limit:
                break
        return out

    @staticmethod
    def inline_keyboard(buttons):
        '''Build a python-telegram-bot InlineKeyboardMarkup (one button per
        row) from cleaned buttons, or None when there is nothing to show.
        Plain bot doubles without the telegram library get None — callers
        must not invent a fake markup object.'''
        cleaned = BroadcastService.clean_inline_buttons(buttons)
        if not cleaned:
            return None
        try:
            from telegram import InlineKeyboardButton, InlineKeyboardMarkup
        except Exception:
            return None
        return InlineKeyboardMarkup(
            [[InlineKeyboardButton(b['label'], url=b['url'])]
             for b in cleaned])

    async def _allowed_group_ids(self, actor_id: int):
        role = await self.center.role_for(actor_id)
        if role == ROLE_MASTER:
            return role, [str(r.get('chat_id') or r.get('_id'))
                          for r in await self.groups.list_groups(
                              active_only=True)]
        return role, await self.groups.visible_group_ids(
            actor_id, self.center.cfg.telegram.admin_id)

    async def _persist_migration(self, old_chat_id, new_chat_id) -> None:
        migrate = getattr(self.groups, 'migrate_group', None)
        if migrate is None:
            return
        try:
            await migrate(old_chat_id, new_chat_id)
            logger.warning('Broadcast group %s migrated to %s',
                           old_chat_id, new_chat_id)
        except Exception:
            logger.warning('Could not persist group migration %s -> %s',
                           old_chat_id, new_chat_id, exc_info=True)

    async def _canonical_group_id(self, chat_id) -> str:
        getter = getattr(self.groups, 'get_group', None)
        chat_id = str(chat_id)
        if getter is None:
            return chat_id
        try:
            record = await getter(chat_id)
        except Exception:
            return chat_id
        if record and record.get('migrated_to'):
            return str(record['migrated_to'])
        return chat_id

    async def _delete_later(self, chat_id, message_id, seconds: float) -> None:
        try:
            await asyncio.sleep(seconds)
            await self.bot.delete_message(chat_id=int(chat_id),
                                          message_id=message_id)
        except Exception:
            logger.debug('Could not auto-delete message %s in %s',
                         message_id, chat_id, exc_info=True)

    async def _send_with_retry(self, method, kwargs):
        '''Send with retries for transient failures:
        - 429 RetryAfter: wait retry_after (capped 30s), retry once.
        - TimedOut: retry ONCE after 2s. Group photo broadcasts were
          intermittently lost here (history shows group TimedOuts on
          otherwise-healthy sends): a request that hangs past the 60s
          read/write timeouts was almost certainly never processed by
          Telegram, so one retry is safe and materially more reliable
          than silently dropping the target.
        - NetworkError (DNS/connect): backoff retries at 2s, 5s.'''
        kwargs = {**SEND_TIMEOUTS, **kwargs}
        timeout_retried = False
        backoff_index = 0
        backoffs = (2, 5)
        last_exc = None
        while True:
            try:
                return await method(**kwargs)
            except RetryAfter as exc:
                await asyncio.sleep(
                    min(float(getattr(exc, 'retry_after', 1) or 1), 30))
                return await method(**kwargs)
            except TimedOut:
                if timeout_retried:
                    raise
                timeout_retried = True
                await asyncio.sleep(2)
                continue
            except NetworkError as exc:
                last_exc = exc
                if backoff_index >= len(backoffs):
                    raise last_exc
                await asyncio.sleep(backoffs[backoff_index])
                backoff_index += 1
                continue

    @staticmethod
    def _media_for_target(media):
        '''Fresh stream per target: a consumed BytesIO would send empty
        files to every target after the first.'''
        if hasattr(media, 'getvalue'):
            fresh = BytesIO(media.getvalue())
            try:
                fresh.name = getattr(media, 'name', 'media')
            except Exception:
                pass
            return fresh
        return media

    async def _eligible_user_ids(self, candidate_ids) -> list[str]:
        '''Filter arbitrary candidate ids to REAL bot-started users:
        a private_seen_at stamp (seen in a private chat), a private
        welcome stamp, or real bot replies (stats messages_sent > 0)
        — and they have not blocked the bot. Group-only members and
        never-started users can never receive a bot-initiated DM
        (Telegram forbids it), so broadcasting to them only produces
        Forbidden failures. A lone chat_history doc does not count.'''
        ids = set()
        for value in candidate_ids or []:
            try:
                ivalue = int(value)
            except (TypeError, ValueError):
                continue
            if ivalue > 0:
                ids.add(ivalue)
        if not ids:
            return []
        eligible = set()
        blocked = set()
        async for doc in self.db.collection('users').find(
                {'_id': {'$in': sorted(ids)}},
                {'_id': 1, 'private_seen_at': 1, 'private_welcome_at': 1,
                 'bot_blocked_at': 1}):
            if doc.get('bot_blocked_at'):
                blocked.add(int(doc['_id']))
                continue
            if doc.get('private_seen_at') or doc.get('private_welcome_at'):
                eligible.add(int(doc['_id']))
        # Real interaction also counts: users with actual bot replies
        # (stats messages_sent > 0) have demonstrably chatted privately.
        # A lone chat_history doc does NOT count on its own (it can be
        # created by a dashboard DM attempt to a never-started user).
        async for doc in self.db.collection('stats').find(
                {'_id': {'$in': sorted(ids)}},
                {'_id': 1, 'messages_sent': 1}):
            if int(doc.get('messages_sent') or 0) > 0:
                eligible.add(int(doc['_id']))
        return [str(value) for value in sorted(eligible - blocked)]

    async def _all_user_ids(self) -> list[str]:
        '''Everyone who ever started or chatted with the bot (any source),
        restricted to users the bot can actually DM (see
        _eligible_user_ids).'''
        ids = set()
        for coll in ('users', 'chat_history', 'stats'):
            async for doc in self.db.collection(coll).find({}, {'_id': 1}):
                try:
                    value = int(doc['_id'])
                except (TypeError, ValueError):
                    continue
                if value > 0:
                    ids.add(value)
        return await self._eligible_user_ids(sorted(ids))

    async def _mark_user_blocked(self, user_id) -> None:
        '''Record a Forbidden delivery: this user blocked the bot (or
        never had a DM channel), so future broadcasts skip them instead
        of failing again every time. Best-effort.'''
        try:
            await self.db.collection('users').update_one(
                {'_id': int(user_id)},
                {'$set': {'bot_blocked_at': datetime.now(timezone.utc)}},
                upsert=True)
        except Exception:
            logger.debug('Could not mark user %s blocked', user_id,
                         exc_info=True)

    @staticmethod
    def _fresh_photo(data) -> BytesIO:
        '''Fresh upload stream per target/chunk: consumed BytesIO files
        would send empty bytes to every later recipient.'''
        raw = data.getvalue() if hasattr(data, 'getvalue') else data
        stream = BytesIO(raw)
        stream.name = 'payment-screenshot.jpg'
        return stream

    @staticmethod
    def _message_file_id(message, kind: str) -> str:
        '''Telegram file_id from a sent media message ('' when unknown).

        Telegram caches uploads server-side: after the first target
        uploads a file, every later target can be sent the file_id —
        no re-upload bytes (the dominant NAT cost of media broadcasts
        to many recipients).'''
        try:
            if message is None:
                return ''
            if kind == 'photo':
                photos = getattr(message, 'photo', None) or ()
                return str(getattr(photos[-1], 'file_id', '') or '') \
                    if photos else ''
            obj = getattr(message, kind, None)
            return str(getattr(obj, 'file_id', '') or '')
        except Exception:
            return ''

    async def _deliver_photo_batch(self, chat_id, items, caption, markup,
                                   file_ids=None):
        '''Send one or more photos to a single chat as grouped albums of at
        most 10 (Telegram's limit), caption on the first photo of each
        album. Album failure falls back to individual photos so the
        receipts still arrive. Returns (message_ids, error).

        `file_ids` (shared across targets of one broadcast) accumulates
        Telegram file_ids per photo index: later targets re-send by
        file_id instead of re-uploading the same bytes.'''
        from telegram import InputMediaPhoto
        ids, error = [], ''
        caption = (caption or '')[:1024] or None
        if file_ids is not None:
            while len(file_ids) < len(items):
                file_ids.append('')
        for start in range(0, len(items), 10):
            chunk = items[start:start + 10]
            if len(chunk) == 1:
                try:
                    cached = file_ids[start] if file_ids else ''
                    kwargs = {'chat_id': int(chat_id),
                              'photo': cached or self._fresh_photo(chunk[0])}
                    if caption:
                        kwargs['caption'] = caption
                    if markup is not None:
                        kwargs['reply_markup'] = markup
                    message = await self._send_with_retry(
                        self.bot.send_photo, kwargs)
                    mid = getattr(message, 'message_id', None)
                    if mid:
                        ids.append(mid)
                    if file_ids is not None and not file_ids[start]:
                        file_ids[start] = self._message_file_id(
                            message, 'photo')
                except ChatMigrated:
                    raise
                except Exception as exc:
                    error = type(exc).__name__
                continue
            media = []
            for index, data in enumerate(chunk):
                cached = file_ids[start + index] if file_ids else ''
                if cached:
                    media.append(InputMediaPhoto(
                        media=cached,
                        caption=caption if index == 0 else None))
                else:
                    media.append(InputMediaPhoto(
                        media=self._fresh_photo(data),
                        filename='payment-screenshot.jpg',
                        caption=caption if index == 0 else None))
            try:
                sent = await self._send_with_retry(
                    self.bot.send_media_group,
                    {'chat_id': int(chat_id), 'media': media})
                for offset, message in enumerate(sent or []):
                    mid = getattr(message, 'message_id', None)
                    if mid:
                        ids.append(mid)
                    if file_ids is not None and offset < len(chunk) \
                            and not file_ids[start + offset]:
                        file_ids[start + offset] = self._message_file_id(
                            message, 'photo')
            except ChatMigrated:
                raise
            except Exception:
                fallback_error = ''
                for index, data in enumerate(chunk):
                    try:
                        cached = file_ids[start + index] if file_ids else ''
                        kwargs = {'chat_id': int(chat_id),
                                  'photo': cached
                                  or self._fresh_photo(data)}
                        if caption:
                            kwargs['caption'] = caption
                        if markup is not None:
                            kwargs['reply_markup'] = markup
                        message = await self._send_with_retry(
                            self.bot.send_photo, kwargs)
                        mid = getattr(message, 'message_id', None)
                        if mid:
                            ids.append(mid)
                        if file_ids is not None \
                                and not file_ids[start + index]:
                            file_ids[start + index] = \
                                self._message_file_id(message, 'photo')
                    except ChatMigrated:
                        if not ids:
                            raise
                        fallback_error = 'ChatMigrated'
                        break
                    except Exception as inner:
                        fallback_error = type(inner).__name__
                error = fallback_error
        return ids, error

    async def send(self, *, actor_id: int, kind: str, text: str,
                   group_ids=None, user_ids=None, all_users=False,
                   media=None, media_list=None, buttons=None,
                   delete_after_seconds: float = 0,
                   audience: str = 'all', allow_user_targets: bool = False,
                   on_progress=None) -> dict:
        '''Send to the selected targets. `on_progress`, when given, is
        awaited after every target with a cumulative
        {done, total, sent, failed, target, kind, ok, error} payload —
        the dashboard uses it for the live progress bar on the Send
        button (streaming endpoint). `media_list` (photo broadcasts)
        sends several images per target as albums of max 10.'''
        kind = str(kind or 'text').casefold()
        if kind not in MEDIA_METHODS:
            return {'ok': False, 'error': f'Unsupported media type: {kind}'}
        batch_items = list(media_list) if media_list else None
        if kind != 'text' and media is None and not batch_items:
            return {'ok': False,
                    'error': f'Media is required for a {kind} broadcast.'}
        audience = str(audience or 'all').casefold()
        if audience not in ('all', 'groups', 'users'):
            return {'ok': False, 'error': f'Unsupported audience: {audience}'}
        text = str(text or '')
        if not text and kind != 'text':
            text = ''
        buttons = self.clean_inline_buttons(buttons)
        markup = self.inline_keyboard(buttons)
        role, allowed = await self._allowed_group_ids(actor_id)
        raw_requested = [str(x) for x in (group_ids or []) if str(x).strip()]
        requested = []
        for value in raw_requested:
            canonical = await self._canonical_group_id(value)
            if canonical not in requested:
                requested.append(canonical)
        if audience == 'users':
            targets = []
        elif requested:
            out_of_scope = [x for x in requested if x not in allowed]
            if out_of_scope:
                return {'ok': False, 'error': 'Groups outside your scope: '
                        + ', '.join(out_of_scope[:10])}
            targets = requested
        else:
            targets = allowed

        # Resolve user recipients up front so the total target count is
        # known before sending starts (progress reporting), and so an
        # unauthorized user broadcast fails before anything is sent.
        recipients = []
        skipped_users = 0
        if audience != 'groups' and (user_ids or all_users):
            if role != ROLE_MASTER and not allow_user_targets:
                return {'ok': False,
                        'error': 'User broadcasts are Master Owner only.'}
            candidates = [str(x) for x in (user_ids or []) if str(x).strip()]
            if all_users and not candidates:
                candidates = await self._all_user_ids()
            # Real data only: never-started / group-only / blocked users
            # are dropped up front (counted as skipped) instead of
            # failing delivery one by one with Forbidden errors.
            recipients = await self._eligible_user_ids(candidates) \
                if candidates else []
            skipped_users = len(candidates) - len(recipients)
        total_targets = len(targets) + len(recipients)
        progress_state = {'done': 0, 'sent': 0, 'failed': 0}
        # Telegram file_id reuse: the first successful upload's file_id
        # is re-sent to every later target instead of re-uploading the
        # same media bytes per recipient (dominant broadcast NAT cost).
        sent_file_id = {'value': ''}
        album_file_ids: list[str] = []

        async def _progress(item):
            progress_state['done'] += 1
            if item.get('ok'):
                progress_state['sent'] += 1
            else:
                progress_state['failed'] += 1
            if on_progress is not None:
                await on_progress(
                    {'done': progress_state['done'], 'total': total_targets,
                     'sent': progress_state['sent'],
                     'failed': progress_state['failed'],
                     'target': item.get('target'), 'kind': item.get('kind'),
                     'ok': bool(item.get('ok')),
                     'error': item.get('error') or ''})

        async def deliver(chat_id, label) -> dict:
            original = str(chat_id)
            current = original
            migrated = False
            while True:
                item = {'target': current, 'kind': label}
                if current != original:
                    item['migrated_from'] = original
                if kind == 'photo' and batch_items:
                    try:
                        msg_ids, batch_error = await self._deliver_photo_batch(
                            current, batch_items, text, markup,
                            file_ids=album_file_ids)
                    except ChatMigrated as exc:
                        new_id = getattr(exc, 'new_chat_id', None)
                        if not migrated and new_id \
                                and str(new_id) != current:
                            await self._persist_migration(
                                current, str(new_id))
                            current = str(new_id)
                            migrated = True
                            continue
                        item['ok'] = False
                        item['error'] = 'ChatMigrated'
                        return item
                    item['message_ids'] = msg_ids
                    if msg_ids:
                        item['message_id'] = msg_ids[0]
                    item['ok'] = bool(msg_ids) and not batch_error
                    if batch_error:
                        item['error'] = batch_error
                    if delete_after_seconds:
                        for mid in msg_ids:
                            asyncio.create_task(self._delete_later(
                                current, mid, float(delete_after_seconds)))
                    return item
                try:
                    method = getattr(self.bot, MEDIA_METHODS[kind])
                    kwargs = {'chat_id': int(current)}
                    if kind == 'text':
                        kwargs['text'] = text
                    else:
                        kwargs[kind] = sent_file_id['value'] \
                            or self._media_for_target(media)
                        if text:
                            kwargs['caption'] = text[:1024]
                    if markup is not None:
                        kwargs['reply_markup'] = markup
                    message = await self._send_with_retry(method, kwargs)
                    if kind != 'text' and not sent_file_id['value']:
                        sent_file_id['value'] = self._message_file_id(
                            message, kind)
                    item['ok'] = True
                    item['message_id'] = getattr(message, 'message_id', None)
                    if delete_after_seconds and item['message_id']:
                        asyncio.create_task(self._delete_later(
                            current, item['message_id'],
                            float(delete_after_seconds)))
                    return item
                except ChatMigrated as exc:
                    new_id = getattr(exc, 'new_chat_id', None)
                    if not migrated and new_id and str(new_id) != current:
                        await self._persist_migration(current, str(new_id))
                        current = str(new_id)
                        migrated = True
                        continue
                    item['ok'] = False
                    item['error'] = 'ChatMigrated'
                    return item
                except Exception as exc:
                    item['ok'] = False
                    item['error'] = type(exc).__name__
                    if label == 'user' \
                            and type(exc).__name__ == 'Forbidden':
                        await self._mark_user_blocked(current)
                    return item

        results = []
        delivered_groups: dict[str, dict] = {}
        paced = False
        for chat_id in targets:
            canonical = await self._canonical_group_id(chat_id)
            if canonical in delivered_groups:
                total_targets = max(0, total_targets - 1)
                continue
            if paced:
                await _broadcast_jitter_sleep()
            paced = True
            item = await deliver(canonical, 'group')
            delivered_groups[canonical] = item
            delivered_groups[str(item.get('target') or canonical)] = item
            results.append(item)
            await _progress(item)

        user_results = []
        if recipients:
            # Users are the bulk targets (hundreds): deliver them
            # concurrently under a semaphore instead of one-by-one.
            # Groups above stay sequential so migration dedup (a group
            # that upgrades mid-broadcast) still resolves correctly.
            # gather preserves recipient order in the results list.
            semaphore = asyncio.Semaphore(BROADCAST_CONCURRENCY)

            async def deliver_user(uid):
                async with semaphore:
                    item = await deliver(uid, 'user')
                await _progress(item)
                return item

            user_results = list(await asyncio.gather(
                *(deliver_user(uid) for uid in recipients)))

        all_results = results + user_results
        sent = sum(1 for r in all_results if r['ok'])
        failed = len(all_results) - sent
        await self.db.add_broadcast({
            'actor_id': actor_id,
            'role': role,
            'kind': kind,
            'scope': 'selected' if requested else 'all_authorized',
            'audience': audience,
            'text': text[:4000],
            'buttons': buttons,
            'delete_after_seconds': float(delete_after_seconds or 0),
            'sent': sent,
            'failed': failed,
            'skipped': skipped_users,
            'results': all_results,
        })
        if all_results:
            empty_error = ''
        elif skipped_users:
            empty_error = (f'No eligible recipients — {skipped_users} '
                           'user(s) skipped (bot start nahi kiya ya '
                           'blocked hai).')
        else:
            empty_error = 'No recipients were selected.'
        return {
            'ok': bool(all_results) and failed == 0,
            'sent': sent,
            'failed': failed,
            'skipped': skipped_users,
            'results': all_results,
            'error': empty_error,
        }


class ScheduleService:
    '''Minute-resolution scheduler for editable dashboard messages.

    Entries without a ``date`` repeat daily; an entry with a ``date``
    (YYYY-MM-DD) fires once on that day and then disables itself. ``kind``
    and ``media`` mirror broadcast media, ``delete_after_seconds`` schedules
    auto-deletion of the sent post, and ``notify_admin`` pings the operator
    chat after a run.

    Template media: a schedule may carry ``template_id`` pointing at a saved
    ``broadcast_templates`` document whose media bytes live in Mongo. Those
    bytes are uploaded to Telegram once (`upload_file`), the returned
    file_id is cached on the schedule entry (`media_file_id`), and every
    later run reuses it. Uploads go through `_upload_media`, which tests
    override; production uses the bot's own `send_*` method (Telegram
    returns the file_id on the sent message), so this works for plain
    Bot API objects as well.
    '''

    def __init__(self, db, groups, bot, admin_id=None, engine=None,
                 web_search=None, templates_coll=None):
        self.db = db
        self.groups = groups
        self.bot = bot
        self.admin_id = admin_id
        self.engine = engine
        self.web_search = web_search
        self._task = None
        # Optional Mongo collection holding broadcast template documents
        # (see DashboardServer.broadcast_templates). When None, template
        # entries simply send as plain text.
        self._templates_coll = templates_coll
        self._payment_svc = None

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
            # 60s cadence: schedules resolve to the minute, so a finer
            # tick only burns queries. list_scheduled is cached for 120s
            # in db.py (save/delete patch the cache), so most ticks cost
            # no query at all unless an entry is due.
            await asyncio.sleep(60)
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug('Scheduled message tick failed', exc_info=True)

    async def _delete_later(self, chat_id, message_id, seconds: float) -> None:
        try:
            await asyncio.sleep(seconds)
            await self.bot.delete_message(chat_id=int(chat_id),
                                          message_id=message_id)
        except Exception:
            logger.debug('Could not auto-delete scheduled message %s in %s',
                         message_id, chat_id, exc_info=True)

    def _payment_service(self):
        service = getattr(self, '_payment_svc', None)
        if service is None or getattr(service, 'db', None) is not self.db:
            from sirchatalot.payment_screenshot import PaymentScreenshotService
            service = PaymentScreenshotService(self.db)
            self._payment_svc = service
        return service

    async def _send_payment_entry(self, entry: dict, targets: list[str]) -> int:
        '''Generate and send payment receipt screenshot(s) to each target.

        A single-template entry sends one fresh receipt per group; batch mode
        (or payment_template='all') sends every design as a Telegram album
        (split into groups of 10) per target.'''
        from telegram import InputFile, InputMediaPhoto
        svc = self._payment_service()
        try:
            cfg = await svc.get_config()
        except Exception:
            logger.debug('Could not load payment screenshot config', exc_info=True)
            cfg = None
        templates = list(svc.templates() or [])
        if not templates:
            logger.warning('No payment screenshot templates available for schedule')
            return 0
        template_id = str(entry.get('payment_template') or '').strip()
        batch = bool(entry.get('payment_batch')) or template_id.casefold() == 'all'
        if template_id.casefold() in ('', 'random', 'all'):
            template_id = ''
        elif batch:
            # Batch of ONE chosen template: repeat that design (fresh
            # transaction data per image) instead of cycling all designs.
            chosen = [t for t in templates
                      if str(t.get('id')) == template_id]
            if chosen:
                templates = chosen
        caption_override = str(entry.get('text') or '').strip()
        ai_prompt = str(entry.get('payment_ai_prompt') or '').strip()
        if ai_prompt:
            try:
                generated_caption = await self._generate_text(ai_prompt)
            except Exception:
                logger.debug('AI caption generation failed for payment schedule',
                             exc_info=True)
                generated_caption = None
            if generated_caption:
                caption_override = str(generated_caption).strip()[:1024]
        delete_after = float(entry.get('delete_after_seconds') or 0)
        entry_sent = 0
        paced = False
        for chat_id in targets:
            try:
                settings = await self.groups.effective_settings(chat_id)
                if settings.get('bot_muted'):
                    continue
                if paced:
                    await _broadcast_jitter_sleep()
                paced = True
                if batch:
                    from sirchatalot.payment_screenshot import batch_template_order
                    try:
                        # Per-schedule count wins over the global config.
                        _bl = entry.get('batch_limit')
                        limit = int(_bl if _bl is not None
                                    else (cfg or {}).get('batch_limit') or 0)
                    except (TypeError, ValueError, AttributeError):
                        limit = 0
                    order = batch_template_order(templates, limit)
                    for start in range(0, len(order), 10):
                        chunk = order[start:start + 10]
                        results = []
                        for meta in chunk:
                            try:
                                results.append(await svc.generate(
                                    meta['id'], config=cfg))
                            except Exception:
                                logger.debug('Could not generate payment screenshot %s',
                                             meta.get('id'), exc_info=True)
                        if not results:
                            continue
                        messages = []
                        if len(results) == 1:
                            result = results[0]
                            caption = caption_override or result['caption']
                            message = await self.bot.send_photo(
                                chat_id=int(chat_id),
                                photo=InputFile(BytesIO(result['jpeg']),
                                                filename='payment-screenshot.jpg'),
                                caption=caption[:1024], **SEND_TIMEOUTS)
                            messages = [message]
                        else:
                            # Raw stream input: PTB sets attach=True for
                            # media-group uploads (a bare InputFile with
                            # attach=False sends no file part and Telegram
                            # rejects it: "media not found").
                            media = [InputMediaPhoto(
                                media=BytesIO(result['jpeg']),
                                filename='payment-screenshot.jpg',
                                caption=((caption_override or result['caption'])[:1024]
                                         if index == 0 else None))
                                for index, result in enumerate(results)]
                            try:
                                sent_messages = await self.bot.send_media_group(
                                    chat_id=int(chat_id), media=media,
                                    **SEND_TIMEOUTS)
                                messages = list(sent_messages or [])
                            except Exception:
                                logger.debug(
                                    'Payment album failed for %s; sending '
                                    'photos individually', chat_id,
                                    exc_info=True)
                                messages = []
                                for result in results:
                                    caption = (caption_override
                                               or result['caption'])
                                    messages.append(await self.bot.send_photo(
                                        chat_id=int(chat_id),
                                        photo=InputFile(
                                            BytesIO(result['jpeg']),
                                            filename='payment-screenshot.jpg'),
                                        caption=caption[:1024],
                                        **SEND_TIMEOUTS))
                        entry_sent += 1
                        if delete_after > 0:
                            for message in messages:
                                message_id = getattr(message, 'message_id', None)
                                if message_id:
                                    asyncio.create_task(self._delete_later(
                                        chat_id, message_id, delete_after))
                else:
                    result = await svc.generate(template_id or None, config=cfg)
                    caption = caption_override or result['caption']
                    message = await self.bot.send_photo(
                        chat_id=int(chat_id),
                        photo=InputFile(BytesIO(result['jpeg']),
                                        filename='payment-screenshot.jpg'),
                        caption=caption[:1024], **SEND_TIMEOUTS)
                    entry_sent += 1
                    if delete_after > 0:
                        message_id = getattr(message, 'message_id', None)
                        if message_id:
                            asyncio.create_task(self._delete_later(
                                chat_id, message_id, delete_after))
            except Exception:
                logger.debug('Could not send payment screenshot to %s',
                             chat_id, exc_info=True)
        return entry_sent

    async def tick(self, now: datetime | None = None) -> int:
        now = now or datetime.now()
        if (await self.db.get_meta('bot_paused')) == '1':
            return 0
        sent = 0
        for entry in await self.db.list_scheduled():
            if not entry.get('enabled', True):
                continue
            try:
                sent += await self._run_entry(entry, now)
            except Exception:
                # One broken entry must never stop the others from firing.
                logger.warning('Scheduled entry %s failed',
                               entry.get('id'), exc_info=True)
        return sent

    async def _generate_text(self, topic: str) -> str | None:
        '''Generate a short group message for an ai_prompt schedule entry.'''
        if self.engine is None:
            return None
        context = ''
        if self.web_search is not None:
            try:
                results = await self.web_search.search(topic)
                snippets = []
                for item in (results or [])[:3]:
                    text = getattr(item, 'snippet', '') or (
                        item.get('snippet', '') if isinstance(item, dict) else '')
                    if text:
                        snippets.append(str(text)[:300])
                if snippets:
                    context = '\nBackground (may be used, verify before quoting):\n' + '\n'.join(snippets)
            except Exception:
                logger.debug('Web context fetch failed for AI schedule', exc_info=True)
        try:
            result = await self.engine.complete([{
                'role': 'user',
                'content': (f'Write one short, friendly Telegram group message on this '
                            f'topic: {topic}{context}\nReply with the message text '
                            f'only, under 600 characters, no markdown fences.'),
            }], max_tokens=500)
        except Exception:
            logger.debug('AI schedule generation failed', exc_info=True)
            return None
        content = result.message.get('content') or ''
        if isinstance(content, list):
            content = ''.join(str(part.get('text') or '') if isinstance(part, dict)
                              else str(part) for part in content)
        text = str(content).strip()
        return text[:2000] or None

    @staticmethod
    def _schedule_dt(value):
        '''Parse a stored ISO timestamp; returns an aware UTC datetime or None.'''
        if isinstance(value, datetime):
            parsed = value
        else:
            text = str(value or '').strip()
            if not text:
                return None
            try:
                parsed = datetime.fromisoformat(text.replace('Z', '+00:00'))
            except ValueError:
                return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed

    @classmethod
    def _interval_due(cls, entry: dict, moment: datetime,
                      interval_minutes: int) -> bool:
        '''Interval auto-broadcast: due once every interval_minutes from the
        previous run (or from creation for the first run).'''
        anchor = (cls._schedule_dt(entry.get('last_run_at'))
                  or cls._schedule_dt(entry.get('created_at')))
        if anchor is None:
            return True
        current = (moment.replace(tzinfo=timezone.utc)
                   if moment.tzinfo is None else moment.astimezone(timezone.utc))
        return (current - anchor) >= timedelta(minutes=interval_minutes)

    async def _run_entry(self, entry: dict, now: datetime) -> int:
        # Interpret the entry in its own timezone. An empty timezone means
        # Asia/Kolkata (the operators' timezone): Render servers run UTC,
        # and without this a "16:01" schedule would silently fire at
        # 21:31 IST instead of 16:01 IST.
        tz = None
        zone_name = str(entry.get('timezone') or '').strip() or 'Asia/Kolkata'
        if zone_name:
            try:
                from zoneinfo import ZoneInfo
                tz = ZoneInfo(zone_name)
            except Exception:
                logger.warning('Invalid schedule timezone %r, using server time',
                               zone_name)
        moment = now.astimezone(tz) if tz is not None else now
        hour = int(entry.get('hour') or 0)
        minute = int(entry.get('minute') or 0)
        run_date = str(entry.get('date') or '')
        try:
            interval_minutes = int(entry.get('interval_minutes') or 0)
        except (TypeError, ValueError):
            interval_minutes = 0
        is_interval = interval_minutes > 0
        if is_interval:
            # Repeating auto-broadcast: stays enabled and fires every
            # interval_minutes. Stamp last_run_at before sending so a
            # concurrent tick cannot fire the same slot twice.
            if not self._interval_due(entry, moment, interval_minutes):
                return 0
            entry = {**entry, 'last_run_at': moment.isoformat()}
            await self.db.save_scheduled(entry)
            run_date = ''
        else:
            scheduled = moment.replace(hour=hour, minute=minute, second=0,
                                       microsecond=0)
            if run_date:
                try:
                    run_day = datetime.strptime(run_date, '%Y-%m-%d').date()
                except ValueError:
                    return 0
                scheduled = datetime.combine(
                    run_day, scheduled.timetz().replace(tzinfo=None))
                if tz is not None:
                    scheduled = scheduled.replace(tzinfo=tz)
            if scheduled.tzinfo is None and moment.tzinfo is not None:
                scheduled = scheduled.replace(tzinfo=moment.tzinfo)
            delta = (moment - scheduled).total_seconds()
            # Daily entries fire within a 15-minute catch-up grace window (server
            # was down at the exact minute); one-time entries within 24h overdue.
            grace = 86400 if run_date else 900
            if delta < 0 or delta >= grace:
                return 0
            key = (f"sched:{scheduled.date()}:{hour}:{minute}:"
                   f"{entry.get('id')}")
            if (await self.db.get_meta(key)) == '1':
                return 0
            await self.db.set_meta(key, '1')
        all_groups = await self.groups.list_groups()
        aliases = {str(g.get('chat_id') or g.get('_id')):
                   str(g.get('migrated_to'))
                   for g in all_groups if g.get('migrated_to')}
        groups = [g for g in all_groups if g.get('status') != 'left']
        targets = [str(g.get('chat_id') or g.get('_id')) for g in groups]
        selected = [aliases.get(str(x), str(x))
                    for x in (entry.get('group_ids') or [])]
        if selected:
            targets = [t for t in targets if t in set(selected)]
        elif entry.get('verified_only', True):
            targets = [str(g.get('chat_id') or g.get('_id'))
                       for g in groups if g.get('status') == 'verified']
        is_payment = (
            str(entry.get('kind') or '').casefold() == 'payment_screenshot'
            or bool(entry.get('payment_screenshot')))
        if is_payment:
            aud = str(entry.get('audience') or '').casefold()
            user_targets = [str(x) for x in (entry.get('user_ids') or [])
                            if str(x).strip()]
            if entry.get('all_users') and not user_targets:
                # BroadcastService._all_user_ids only reads self.db.
                user_targets = await BroadcastService._all_user_ids(self)
            if aud == 'users':
                targets = []
            elif aud == 'groups':
                user_targets = []
            all_targets = list(dict.fromkeys(list(targets) + user_targets))
            payment_sent = await self._send_payment_entry(entry, all_targets)
            if entry.get('notify_admin') and self.admin_id and payment_sent:
                try:
                    await self.bot.send_message(
                        chat_id=int(self.admin_id), **SEND_TIMEOUTS,
                        text=(f"Scheduled payment screenshot sent to "
                              f"{payment_sent} target(s)"))
                except Exception:
                    logger.debug('Could not notify admin about scheduled '
                                 'payment screenshot', exc_info=True)
            if run_date:
                await self.db.save_scheduled({**entry, 'enabled': False})
            return payment_sent
        kind = str(entry.get('kind') or 'text').casefold()
        if kind not in MEDIA_METHODS:
            kind = 'text'
        # Resolve the media to send. Plain schedules carry a Telegram
        # file_id in ``media``. Template schedules carry a template_id:
        # reuse the cached file_id when present, otherwise upload the
        # template's stored bytes once and cache the returned file_id on
        # the entry so later runs never re-upload.
        media_file_id = str(entry.get('media') or '')
        template_id = str(entry.get('template_id') or '')
        if template_id and self._templates_coll is not None:
            if not media_file_id:
                media_file_id = await self._template_media_file_id(entry)
            if media_file_id:
                kind = str(entry.get('template_kind') or kind).casefold()
                if kind not in MEDIA_METHODS or kind == 'text':
                    kind = 'text'
        if kind != 'text' and not media_file_id:
            # A media schedule without media sends as plain text instead
            # of failing on every target.
            kind = 'text'
        # Inline buttons: prefer the entry's own snapshot, fall back to the
        # template's current buttons for template-backed schedules.
        buttons = BroadcastService.clean_inline_buttons(entry.get('buttons'))
        if template_id and not buttons and self._templates_coll is not None:
            try:
                tdoc = await self._templates_coll.find_one(
                    {'_id': template_id})
                if tdoc:
                    buttons = BroadcastService.clean_inline_buttons(
                        tdoc.get('buttons'))
            except Exception:
                logger.debug('Could not load template buttons', exc_info=True)
        markup = BroadcastService.inline_keyboard(buttons)
        entry_sent = 0
        entry_text = str(entry.get('text') or '')
        if entry.get('ai_prompt'):
            generated = await self._generate_text(str(entry['ai_prompt']))
            if generated:
                entry_text = generated
        paced = False
        for chat_id in targets:
            current_chat = str(chat_id)
            migrated = False
            try:
                while True:
                    settings = await self.groups.effective_settings(
                        current_chat)
                    if settings.get('bot_muted'):
                        break
                    if paced:
                        await _broadcast_jitter_sleep()
                    paced = True
                    method = getattr(self.bot, MEDIA_METHODS[kind])
                    kwargs = {'chat_id': int(current_chat), **SEND_TIMEOUTS}
                    text = entry_text
                    if kind == 'text':
                        kwargs['text'] = text
                    else:
                        kwargs[kind] = media_file_id
                        if text:
                            kwargs['caption'] = text[:1024]
                    if markup is not None:
                        kwargs['reply_markup'] = markup
                    try:
                        message = await method(**kwargs)
                    except ChatMigrated as exc:
                        new_id = getattr(exc, 'new_chat_id', None)
                        if not migrated and new_id \
                                and str(new_id) != current_chat:
                            await self._persist_migration(
                                current_chat, str(new_id))
                            current_chat = str(new_id)
                            migrated = True
                            continue
                        raise
                    entry_sent += 1
                    delete_after = float(
                        entry.get('delete_after_seconds') or 0)
                    message_id = getattr(message, 'message_id', None)
                    if delete_after > 0 and message_id:
                        asyncio.create_task(self._delete_later(
                            current_chat, message_id, delete_after))
                    break
            except Exception:
                logger.debug('Could not send scheduled message to %s',
                             current_chat, exc_info=True)
        if entry.get('notify_admin') and self.admin_id and entry_sent:
            try:
                await self.bot.send_message(
                    chat_id=int(self.admin_id),
                    **SEND_TIMEOUTS,
                    text=(f"Scheduled message sent to {entry_sent} group(s): "
                          f"{entry_text[:200]}"))
            except Exception:
                logger.debug('Could not notify admin about scheduled message',
                             exc_info=True)
        if run_date:
            await self.db.save_scheduled({**entry, 'enabled': False})
        return entry_sent

    async def _upload_media(self, kind: str, stream, filename: str = 'media',
                            chat_id: int = 0) -> str | None:
        '''Upload template media to Telegram once and return its file_id.

        Uses the bot's ``upload_file`` when available (python-telegram-bot
        bots expose it); otherwise falls back to sending the file to the
        admin chat's private chat — no, to ``chat_id`` (the first target
        group) via the matching send method and reading the file_id off
        the sent message. Returns None when neither works, so callers can
        degrade to text-only instead of failing every run.'''
        bot = self.bot
        if bot is None:
            return None
        upload = getattr(bot, 'upload_file', None)
        if callable(upload):
            try:
                fresh = stream
                if hasattr(stream, 'getvalue'):
                    fresh = BytesIO(stream.getvalue())
                    try:
                        fresh.name = filename
                    except Exception:
                        pass
                result = await upload(chat_id=int(chat_id), file=fresh)
                file_id = getattr(result, 'file_id', None) or (
                    result.get('file_id') if isinstance(result, dict) else None)
                if file_id:
                    return str(file_id)
            except Exception:
                logger.debug('Template media upload via upload_file failed',
                             exc_info=True)
        method_name = MEDIA_METHODS.get(kind)
        if not method_name or kind == 'text':
            return None
        method = getattr(bot, method_name, None)
        if not callable(method):
            return None
        try:
            fresh = BytesIO(stream.getvalue()) if hasattr(stream, 'getvalue') \
                else stream
            try:
                fresh.name = filename
            except Exception:
                pass
            message = await method(chat_id=int(chat_id), **SEND_TIMEOUTS,
                                   **{kind: fresh})
        except Exception:
            logger.debug('Template media upload via send method failed',
                         exc_info=True)
            return None
        media_obj = getattr(message, kind, None)
        file_id = getattr(media_obj, 'file_id', None)
        return str(file_id) if file_id else None

    async def _template_media_file_id(self, entry: dict) -> str:
        '''Upload the template's stored media once, cache the Telegram
        file_id back onto the schedule entry, and return it ('' when the
        template/media is missing or unuploadable).'''
        template_id = str(entry.get('template_id') or '')
        if not template_id or self._templates_coll is None:
            return ''
        try:
            doc = await self._templates_coll.find_one({'_id': template_id})
        except Exception:
            logger.debug('Could not load broadcast template %s', template_id,
                         exc_info=True)
            return ''
        if not doc or not (doc.get('media_data') or doc.get('media_key')):
            return ''
        raw = None
        if doc.get('media_key'):
            # New templates keep media in Filebase; fetch it there first.
            try:
                from sirchatalot.storage import load_client

                client = await load_client(self.db)
                if client is not None:
                    bucket = doc.get('media_bucket') or client.bucket
                    raw = await client.for_bucket(bucket).get_object(
                        doc['media_key'])
            except Exception:
                logger.debug('Could not load template media from storage',
                             exc_info=True)
        if not raw and doc.get('media_data'):
            # Legacy templates stored the bytes as base64 in Mongo.
            import base64 as _b64

            try:
                raw = _b64.b64decode(str(doc['media_data']))
            except Exception:
                return ''
        if not raw:
            return ''
        kind = str(doc.get('kind') or entry.get('template_kind') or 'photo')
        if kind not in MEDIA_METHODS or kind == 'text':
            return ''
        stream = BytesIO(raw)
        try:
            stream.name = str(doc.get('media_name') or 'template-media')
        except Exception:
            pass
        # Upload to the first selected group (a real chat the bot can post
        # to); fall back to any verified group, then the admin chat.
        chat_id = 0
        try:
            groups = [g for g in await self.groups.list_groups()
                      if g.get('status') != 'left']
            ids = {str(g.get('chat_id') or g.get('_id')): g for g in groups}
            for gid in (entry.get('group_ids') or []):
                if str(gid) in ids:
                    chat_id = int(str(gid))
                    break
            if not chat_id:
                for g in groups:
                    if g.get('status') == 'verified':
                        chat_id = int(str(g.get('chat_id') or g.get('_id')))
                        break
        except Exception:
            chat_id = 0
        if not chat_id and self.admin_id:
            chat_id = int(self.admin_id)
        file_id = await self._upload_media(
            kind, stream, str(doc.get('media_name') or 'template-media'),
            chat_id=chat_id)
        if file_id:
            try:
                await self.db.save_scheduled({
                    **entry, 'media': file_id, 'media_file_id': file_id})
            except Exception:
                logger.debug('Could not cache template file_id on schedule',
                             exc_info=True)
        return file_id or ''


def new_schedule_id() -> str:
    return secrets.token_hex(6)
