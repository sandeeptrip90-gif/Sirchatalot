'''
Multi-bot runtime manager (Phase 2-3 of the multi-login/multi-bot build).

One process hosts every bot: the primary bot is the Application the
dashboard was built around; each additional bot gets its own PTB
Application (started/stopped manually on the shared event loop), its own
AppConfig copy (own Telegram token, shared model settings) and its own
Database pointed at a dedicated MongoDB database (``<base>_b<botid>``),
so telegram data, persona, schedules and RAG knowledge never mix.

Bot records live in the control (primary) database collection
``platform_bots``; tokens are stored encrypted with the persistent
Mongo encryption key. The dashboard resolves the active bot per request
(cookie/header) and every handler then runs against that bot's
db/cfg/application (see DashboardServer properties).
'''

from __future__ import annotations

import asyncio
import inspect
import secrets
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

import aiohttp

from sirchatalot.db import Database, _decrypt_value, _encrypt_value, secret_unreadable
from sirchatalot.logging_setup import get_logger

logger = get_logger('multi_bot')

PRIMARY_BOT_ID = 'primary'


class _NoopWatchdog:
    '''Stand-in watchdog for secondary bots (the primary bot keeps the real
    ConnectionWatchdog; secondaries must not fight over heartbeat files).'''

    restart_requested = False

    def start(self, application) -> None:
        pass

    async def stop(self) -> None:
        pass


class _NoopRunner:
    async def cleanup(self) -> None:
        pass


async def _shutdown_application(app) -> None:
    '''Tear down a manually-started secondary Application the same way
    run_polling would: updater.stop -> app.stop -> post_stop -> shutdown ->
    post_shutdown (which stops scheduler/learning/MCP and closes the bot DB).
    Application.shutdown() alone does NOT run the callbacks we registered.'''
    if app is None:
        return
    try:
        updater = getattr(app, 'updater', None)
        if updater is not None and getattr(updater, 'running', False):
            await updater.stop()
    except Exception:
        logger.debug('Could not stop updater', exc_info=True)
    try:
        if getattr(app, 'running', False):
            await app.stop()
    except Exception:
        logger.debug('Could not stop application', exc_info=True)
    post_stop = getattr(app, 'post_stop', None)
    if post_stop is not None:
        try:
            result = post_stop(app)
            if inspect.isawaitable(result):
                await result
        except Exception:
            logger.debug('post_stop failed', exc_info=True)
    try:
        await app.shutdown()
    except Exception:
        logger.debug('Could not shut down application', exc_info=True)
    post_shutdown = getattr(app, 'post_shutdown', None)
    if post_shutdown is not None:
        try:
            result = post_shutdown(app)
            if inspect.isawaitable(result):
                await result
        except Exception:
            logger.warning('post_shutdown failed for secondary bot', exc_info=True)


@dataclass
class BotRuntime:
    bot_id: str
    record: dict
    cfg: object = None
    db: object = None
    application: object = None
    task: object = None
    status: str = 'stopped'
    error: str = ''


async def verify_bot_token(token: str) -> dict:
    '''Verify a BotFather token via getMe. Returns {id, username, first_name}
    or raises ValueError with a user-facing message.'''
    token = str(token or '').strip()
    if ':' not in token or len(token) < 20:
        raise ValueError('Paste a valid BotFather token (looks like 123456:ABC-...)')
    try:
        timeout = aiohttp.ClientTimeout(total=15)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(
                    f'https://api.telegram.org/bot{token}/getMe') as response:
                data = await response.json(content_type=None)
    except Exception as exc:
        raise ValueError(
            f'Could not reach Telegram to verify this token ({type(exc).__name__})') from exc
    if not data.get('ok'):
        raise ValueError(str(data.get('description') or 'Telegram rejected this token'))
    result = data.get('result') or {}
    return {'id': int(result.get('id') or 0),
            'username': result.get('username') or '',
            'first_name': result.get('first_name') or ''}


def _iso(value):
    return value.isoformat() if isinstance(value, datetime) else value


class BotManager:
    '''Registry + runtime host for all bots in this process.'''

    def __init__(self, control_db=None, primary_cfg=None,
                 primary_application=None, primary_db=None):
        self.control_db = control_db or primary_db
        self.primary_db = primary_db or control_db
        self.primary_cfg = primary_cfg
        # Pristine base-config snapshot taken at construction time (before
        # the primary's dashboard overrides are applied to the shared cfg
        # object in main()). Secondary bots start from THIS snapshot plus
        # their own overrides only — the primary's applied chat/telegram/
        # feature settings must never leak into another bot's config.
        # AI model connections still arrive shared via dashboard-overrides
        # merging at each bot's apply_overrides() step.
        self._base_cfg = (primary_cfg.model_copy(deep=True)
                          if primary_cfg is not None else None)
        self.primary_application = primary_application
        self.runtimes: dict[str, BotRuntime] = {}
        self._primary_ensured = False
        # Last full primary-record check (monotonic). Dashboard requests
        # resolve bot context per request; without throttling every API
        # call (incl. 10-15s frontend polls) paid a Mongo round-trip in
        # ensure_primary_bot even though the record was already seeded.
        self._primary_checked_at = 0.0

    # ---- registry (control database) ----

    def coll(self):
        return self.control_db.collection('platform_bots')

    def register_primary(self, cfg, db, application) -> BotRuntime:
        self.primary_cfg = cfg
        if self._base_cfg is None and cfg is not None:
            # First registration wins: never overwrite the pristine
            # snapshot with an already-override-mutated primary cfg.
            try:
                self._base_cfg = cfg.model_copy(deep=True)
            except Exception:
                self._base_cfg = None
        self.primary_db = db
        if self.control_db is None:
            self.control_db = db
        self.primary_application = application
        record = {'_id': PRIMARY_BOT_ID, 'name': 'Primary bot',
                  'is_primary': True, 'db_name': getattr(db, 'db_name', ''),
                  'status': 'active'}
        runtime = BotRuntime(PRIMARY_BOT_ID, record, cfg=cfg, db=db,
                             application=application, status='active')
        self.runtimes[PRIMARY_BOT_ID] = runtime
        return runtime

    async def _primary_bot_identity(self):
        bot = getattr(self.primary_application, 'bot', None)
        if bot is not None and hasattr(bot, 'get_me'):
            try:
                me = await asyncio.wait_for(bot.get_me(), timeout=5)
                return int(getattr(me, 'id', 0) or 0), getattr(me, 'username', '') or ''
            except Exception:
                logger.debug('Could not read primary bot identity', exc_info=True)
        username = getattr(bot, 'username', '') or '' if bot is not None else ''
        return 0, username

    async def ensure_primary_bot(self) -> dict | None:
        '''Seed the primary bot record once (migration of the existing
        single bot into the registry). Safe to call on every request.

        Throttled: after a successful check, repeat calls within 60s
        return immediately without a Mongo round-trip (this runs on
        every dashboard API request, including frontend polls). The
        periodic re-check keeps the identity/token backfill self-healing.'''
        if self._primary_ensured \
                and time.monotonic() - self._primary_checked_at < 60.0:
            return {'_id': PRIMARY_BOT_ID, 'is_primary': True,
                    'status': 'active'}
        try:
            doc = await self.coll().find_one({'_id': PRIMARY_BOT_ID})
            if doc:
                # Backfill identity/token/owner if the first seed ran before
                # the real Application or dashboard overrides existed.
                patch = {}
                if not doc.get('telegram_bot_id') or not doc.get('token_encrypted'):
                    tg_id, username = await self._primary_bot_identity()
                    token = (getattr(self.primary_cfg.telegram, 'token', '') or '').strip() \
                        if self.primary_cfg is not None else ''
                    if tg_id and not doc.get('telegram_bot_id'):
                        patch['telegram_bot_id'] = tg_id
                    if username and not doc.get('username'):
                        patch['username'] = username
                    if token and not doc.get('token_encrypted'):
                        patch['token_encrypted'] = _encrypt_value(token)
                admins = self._primary_admin_ids()
                if admins and str(doc.get('owner_id') or '') in ('', 'operator'):
                    patch['owner_id'] = str(admins[0])
                if patch:
                    patch['updated_at'] = datetime.now(timezone.utc)
                    await self.coll().update_one(
                        {'_id': PRIMARY_BOT_ID}, {'$set': patch})
                    doc = {**doc, **patch}
                self._primary_ensured = True
                self._primary_checked_at = time.monotonic()
                return doc
            token = (getattr(self.primary_cfg.telegram, 'token', '') or '').strip() \
                if self.primary_cfg is not None else ''
            admins = self._primary_admin_ids()
            tg_id, username = await self._primary_bot_identity()
            now = datetime.now(timezone.utc)
            doc = {
                '_id': PRIMARY_BOT_ID,
                'owner_id': str(admins[0]) if admins else 'operator',
                'name': 'Primary bot',
                'telegram_bot_id': tg_id or None,
                'username': username,
                'token_encrypted': _encrypt_value(token) if token else '',
                'db_name': getattr(self.control_db, 'db_name', ''),
                'is_primary': True, 'status': 'active',
                'created_at': now, 'updated_at': now,
            }
            await self.coll().update_one({'_id': PRIMARY_BOT_ID},
                                         {'$set': doc}, upsert=True)
            self._primary_ensured = True
            self._primary_checked_at = time.monotonic()
            return doc
        except Exception:
            logger.debug('Could not seed primary bot record', exc_info=True)
            return None

    def _primary_admin_ids(self) -> list[int]:
        tg = getattr(self.primary_cfg, 'telegram', None) \
            if self.primary_cfg is not None else None
        admins = []
        if tg is None:
            return admins
        if getattr(tg, 'admin_id', None) is not None:
            admins.append(int(tg.admin_id))
        for value in getattr(tg, 'admin_ids', None) or []:
            if value is not None and int(value) not in admins:
                admins.append(int(value))
        return admins

    async def get_record(self, bot_id: str) -> dict | None:
        if not bot_id:
            return None
        try:
            return await self.coll().find_one({'_id': str(bot_id)})
        except Exception:
            logger.debug('Could not load bot record %s', bot_id, exc_info=True)
            return None

    async def list_records(self) -> list[dict]:
        await self.ensure_primary_bot()
        try:
            return [doc async for doc in self.coll().find({})]
        except Exception:
            logger.debug('Could not list bot records', exc_info=True)
            return []

    def bot_view(self, record: dict, runtime: BotRuntime | None = None) -> dict:
        status = runtime.status if runtime is not None \
            else str(record.get('status') or 'stopped')
        return {
            'id': str(record.get('_id')),
            'name': record.get('name') or '',
            'username': record.get('username') or '',
            'telegram_bot_id': record.get('telegram_bot_id'),
            'owner_id': str(record.get('owner_id') or ''),
            'is_primary': bool(record.get('is_primary')),
            'status': status,
            'error': (runtime.error if runtime else '') or record.get('last_error') or '',
            'db_name': record.get('db_name') or '',
            'created_at': _iso(record.get('created_at')),
            'updated_at': _iso(record.get('updated_at')),
        }

    # ---- create / start / stop / delete ----

    async def create_bot(self, owner_id: str, token: str, name: str = '') -> dict:
        info = await verify_bot_token(token)
        if not info['id']:
            raise ValueError('Telegram did not return a bot id for this token')
        async for doc in self.coll().find({'telegram_bot_id': info['id']}):
            raise ValueError('This Telegram bot is already added')
        if self.primary_cfg is not None:
            tg_id, _u = await self._primary_bot_identity()
            if tg_id and tg_id == info['id']:
                raise ValueError('This Telegram bot is already added (primary bot)')
        bot_id = secrets.token_hex(6)
        while await self.coll().find_one({'_id': bot_id}):
            bot_id = secrets.token_hex(6)
        base_db = getattr(self.control_db, 'db_name', '') or 'sirchatalot'
        now = datetime.now(timezone.utc)
        doc = {
            '_id': bot_id,
            'owner_id': str(owner_id),
            'name': str(name or '').strip()[:80] or (f"@{info['username']}" if info['username'] else 'Bot'),
            'telegram_bot_id': info['id'],
            'username': info['username'],
            'token_encrypted': _encrypt_value(str(token).strip()),
            'db_name': f'{base_db}_b{bot_id}',
            'is_primary': False, 'status': 'starting',
            'created_at': now, 'updated_at': now,
        }
        await self.coll().insert_one(doc)
        try:
            await self.start_bot(doc)
        except Exception as exc:
            logger.warning('New bot %s failed to start: %s', bot_id, exc)
            doc = await self.get_record(bot_id) or doc
        return doc

    async def _set_status(self, bot_id: str, status: str, error: str = '') -> None:
        try:
            await self.coll().update_one(
                {'_id': str(bot_id)},
                {'$set': {'status': status, 'last_error': error[:300],
                          'updated_at': datetime.now(timezone.utc)}})
        except Exception:
            logger.debug('Could not update bot %s status', bot_id, exc_info=True)

    async def _monitor(self, runtime: BotRuntime) -> None:
        try:
            while True:
                await asyncio.sleep(10)
                app = runtime.application
                updater = getattr(app, 'updater', None) if app is not None else None
                if app is None or not getattr(app, 'running', False) \
                        or (updater is not None
                            and not getattr(updater, 'running', False)):
                    break
        except asyncio.CancelledError:
            raise
        if runtime.status == 'active':
            runtime.status = 'stopped'
            await self._set_status(runtime.bot_id, 'stopped')
        if self.runtimes.get(runtime.bot_id) is runtime:
            self.runtimes.pop(runtime.bot_id, None)
        await _shutdown_application(runtime.application)

    async def start_bot(self, record: dict) -> BotRuntime:
        bot_id = str(record.get('_id') or '')
        if bot_id == PRIMARY_BOT_ID:
            runtime = self.runtimes.get(PRIMARY_BOT_ID)
            if runtime is None:
                runtime = self.register_primary(
                    self.primary_cfg, self.primary_db, self.primary_application)
            runtime.status = 'active'
            return runtime
        existing = self.runtimes.get(bot_id)
        if existing is not None and existing.application is not None \
                and existing.status == 'active' \
                and getattr(existing.application, 'running', False):
            return existing
        stored = str(record.get('token_encrypted') or '')
        if secret_unreadable(stored):
            await self._set_status(bot_id, 'error', 'Stored bot token is unreadable; re-create this bot')
            raise RuntimeError('Stored bot token is unreadable (encryption key changed); re-create this bot')
        token = _decrypt_value(stored).strip()
        if not token:
            await self._set_status(bot_id, 'error', 'Bot token is missing')
            raise RuntimeError('Bot token is missing')
        if self.primary_cfg is None:
            raise RuntimeError('Primary configuration is not available yet')
        from telegram import Update

        from sirchatalot.app import build_application

        # Start from the pristine base snapshot (not the primary's
        # override-mutated cfg); this bot's own dashboard overrides are
        # applied on top in build_application/post_init. inherit_db is
        # kept ONLY for reading shared AI model connections.
        base_cfg = self._base_cfg or self.primary_cfg
        cfg = base_cfg.model_copy(deep=True)
        cfg.telegram.token = token
        bot_db = Database(
            db_name=str(record.get('db_name') or ''),
            inherit_db=self.primary_db or self.control_db)
        application = build_application(cfg, bot_db, _NoopWatchdog(),
                                        shared_bot_data={},
                                        enable_dashboard=False)
        runtime = BotRuntime(bot_id, dict(record), cfg=cfg, db=bot_db,
                             application=application, status='starting')
        self.runtimes[bot_id] = runtime
        try:
            await application.initialize()
            post_init = getattr(application, 'post_init', None)
            if post_init is not None:
                await post_init(application)
            await application.start()
            net = cfg.telegram.network
            await application.updater.start_polling(
                poll_interval=net.poll_interval,
                timeout=int(net.poll_timeout),
                allowed_updates=Update.ALL_TYPES,
                bootstrap_retries=-1)
        except Exception as exc:
            runtime.status = 'error'
            runtime.error = f'{type(exc).__name__}: {exc}'[:300]
            await self._set_status(bot_id, 'error', runtime.error)
            logger.warning('Bot %s failed to start', bot_id, exc_info=True)
            await _shutdown_application(application)
            self.runtimes.pop(bot_id, None)
            raise
        runtime.status = 'active'
        runtime.error = ''
        runtime.task = asyncio.create_task(self._monitor(runtime))
        await self._set_status(bot_id, 'active')
        logger.info('Bot %s (@%s) started', bot_id,
                    record.get('username') or '?')
        return runtime

    async def stop_bot(self, bot_id: str) -> None:
        if bot_id == PRIMARY_BOT_ID:
            raise ValueError('The primary bot cannot be stopped')
        runtime = self.runtimes.pop(str(bot_id), None)
        if runtime is not None:
            runtime.status = 'stopping'
            if runtime.task is not None:
                runtime.task.cancel()
                runtime.task = None
            app = runtime.application
            if app is not None:
                await _shutdown_application(app)
        await self._set_status(bot_id, 'stopped')

    async def delete_bot(self, bot_id: str) -> None:
        if bot_id == PRIMARY_BOT_ID:
            raise ValueError('The primary bot cannot be deleted')
        record = await self.get_record(bot_id)
        await self.stop_bot(bot_id)
        try:
            await self.coll().delete_one({'_id': str(bot_id)})
        except Exception:
            logger.debug('Could not delete bot record %s', bot_id, exc_info=True)
        db_name = str((record or {}).get('db_name') or '')
        if db_name:
            try:
                client = getattr(self.control_db, '_client', None)
                if client is not None:
                    await client.drop_database(db_name)
            except Exception:
                logger.warning('Could not drop database for deleted bot %s', bot_id, exc_info=True)

    async def restore_active_bots(self) -> None:
        '''Start every registry bot marked active (called at boot).'''
        for record in await self.list_records():
            if str(record.get('_id') or '') == PRIMARY_BOT_ID:
                continue
            if str(record.get('status') or '') not in ('active', 'starting'):
                continue
            try:
                await self.start_bot(record)
            except Exception:
                logger.warning('Could not restore bot %s at startup',
                               record.get('_id'), exc_info=True)
