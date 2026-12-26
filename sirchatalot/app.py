'''
Application wiring: build services from config, register handlers, run polling.
'''

import asyncio
import contextlib
import os
import re
import sys
import time

from telegram import BotCommandScopeChat, BotCommandScopeDefault, Update
from telegram.error import InvalidToken
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    ChatMemberHandler,
    CommandHandler,
    MessageHandler,
    filters,
)

from sirchatalot.chat_manager import ChatManager
from sirchatalot.config import (AppConfig, ConfigError, TelegramNetworkConfig,
                                WebSearchConfig, load_config)
from sirchatalot.dashboard import (DashboardServer, apply_overrides,
                                  load_overrides, save_overrides)
from sirchatalot.db import COMMON_USER, Database
from sirchatalot.health import HEARTBEAT_PATH, write_heartbeat
from sirchatalot.logging_setup import get_logger, setup_logging
from sirchatalot.model_registry import ModelRegistry
from sirchatalot.tg import handlers
from sirchatalot.tg.services import Services

logger = get_logger('app')

COMMON_FILES_DIR = './data/files/common'


def safe_error_text(error) -> str:
    '''Redact connection strings before an error reaches a log or Telegram.'''
    text = f'{type(error).__name__}: {error}'
    return re.sub(r'mongodb(?:\+srv)?://[^\s@]+@', 'mongodb://<redacted>@', text)[:200]

DOCUMENT_FILTER = (
    filters.Document.MimeType('application/pdf')
    | filters.Document.MimeType('application/msword')
    | filters.Document.MimeType('application/vnd.openxmlformats-officedocument.wordprocessingml.document')
    | filters.Document.MimeType('application/vnd.ms-powerpoint')
    | filters.Document.MimeType('application/vnd.openxmlformats-officedocument.presentationml.presentation')
    | filters.Document.MimeType('text/plain')
    | filters.Document.MimeType('text/csv')
    | filters.Document.MimeType('text/markdown')
    # clients often send text files with a generic mime type; match by extension too
    | filters.Document.FileExtension('txt')
    | filters.Document.FileExtension('md')
    | filters.Document.FileExtension('csv')
    | filters.Document.FileExtension('log')
)


def build_services(cfg: AppConfig, db: Database) -> Services:
    registry = ModelRegistry(cfg, db)

    async def _auto_vision_off(model_name: str) -> None:
        '''Server rejected image input: turn this model's Vision toggle
        OFF live and persist it in the dashboard overrides so it stays
        off after restart (history then flattens to text instead of
        failing every turn).'''
        eng = registry.engines.get(model_name)
        if eng is not None and eng.spec.vision:
            eng.spec.vision = False
        for spec in cfg.models:
            if spec.name == model_name and spec.vision:
                spec.vision = False
        from sirchatalot.dashboard import persist_model_vision_off
        await persist_model_vision_off(db, model_name)

    registry.on_vision_unsupported = _auto_vision_off

    image_engine = None
    if cfg.image_generation is not None:
        from sirchatalot.media.images import ImageEngine
        image_engine = ImageEngine(cfg.image_generation, end_user_id=cfg.chat.end_user_id,
                                   proxy=cfg.proxies.llm)

    audio_engine = None
    if cfg.audio is not None:
        from sirchatalot.media.audio import AudioEngine
        audio_engine = AudioEngine(cfg.audio, proxy=cfg.proxies.llm)

    from sirchatalot.tools.web import UrlOpener, make_search_engine
    # Keep keyless web search available in chat even when optional URL-opening
    # configuration is absent. DuckDuckGo is the default; Tavily is used as a
    # secondary provider when TAVILY_API_KEY is configured.
    search_cfg = (cfg.web.search if cfg.web and cfg.web.search
                  else WebSearchConfig(provider='duckduckgo'))
    web_search = make_search_engine(search_cfg, proxy=cfg.proxies.search)
    web_search.settings_store = db
    url_opener = None
    if cfg.web is not None:
        if cfg.web.url_open is not None and cfg.web.url_open.enabled:
            url_opener = UrlOpener(cfg.web.url_open, proxy=cfg.proxies.jina)

    files_proc = None
    files_rag = None
    if cfg.files is not None:
        from sirchatalot.files.embeddings import make_embeddings_engine
        from sirchatalot.files.extract import FilesProcessor
        from sirchatalot.files.rag import FilesRAG
        files_proc = FilesProcessor()
        files_rag = FilesRAG(cfg.files, make_embeddings_engine(cfg.files.embeddings,
                                                              proxy=cfg.proxies.llm),
                             db=db)

    memory = None
    if cfg.memory is not None:
        from sirchatalot.memory import MemoryStore
        memory = MemoryStore(cfg.memory, db)

    from sirchatalot.commands import CommandCenter
    from sirchatalot.groups import GroupStore
    from sirchatalot.learning_loop import LearningService
    from sirchatalot.model_registry import summary_engine
    from sirchatalot.persona import PersonaStore
    persona = PersonaStore(db)
    groups = GroupStore(db)
    learning = LearningService(persona, summary_engine(registry))

    chat = ChatManager(cfg, db, registry,
                       image_engine=image_engine, audio_engine=audio_engine,
                       web_search=web_search, url_opener=url_opener,
                       files_rag=files_rag, memory=memory, persona=persona,
                       learning_collector=learning.collect,
                       training_collector=learning.capture_turn)
    commands = CommandCenter(cfg, db, persona, groups)
    services = Services(cfg=cfg, db=db, registry=registry, chat=chat,
                        files_proc=files_proc, files_rag=files_rag,
                        persona=persona, groups=groups, commands=commands,
                        web_search=web_search, url_opener=url_opener,
                        learning=learning)
    commands.services = services
    return services


def embeddings_fingerprint(cfg: AppConfig) -> str:
    emb = cfg.files.embeddings
    if emb.provider == 'local':
        return 'local:onnx-minilm-l6-v2'
    return f'{emb.provider}:{emb.model}:{emb.base_url or "default"}'


async def _document_text(services: Services, owner: str, filename: str,
                        files_dir: str) -> str | None:
    '''Get the text of a registered document, preferring the original in GridFS.
    The local path is only a fallback for files uploaded by older versions.'''
    blob = await services.db.get_document(owner, filename)
    if blob is not None:
        return await services.files_proc.convert_bytes_to_text(blob, filename)
    path = os.path.join(files_dir, owner, filename)
    if os.path.exists(path):
        return await services.files_proc.convert_to_text(path)
    return None


async def reindex_registered_documents(services: Services,
                                       files_dir: str = './data/files',
                                       ) -> tuple[int, int, int]:
    '''Process every registered document from its stored original.

    Covers both the user-facing ``files`` registry and originals that were
    only stored through the document registry (e.g. a group's transcript /
    admin-statements memory), skipping anything already handled by the
    first pass. Returns (reindexed, missing, failed).'''
    reindexed = missing = failed = 0
    handled = set()
    for owner in await services.db.list_file_owners():
        for entry in await services.db.list_files(owner):
            filename = entry['filename']
            handled.add((str(owner), str(filename)))
            text = await _document_text(services, owner, filename, files_dir)
            if text is None:
                logger.warning('Source file missing, dropping from registry: %s/%s',
                               owner, filename)
                await services.db.delete_file(owner, filename)
                missing += 1
                continue
            processed = await services.files_rag.process_text(
                text, user_id=owner, filename=filename)
            if processed:
                reindexed += 1
            else:
                failed += 1
                await services.db.upsert_file(owner, filename, entry['summary'], False)
                logger.error('Could not reindex %s/%s', owner, filename)
    for doc in await services.db.list_rag_documents():
        owner = str(doc.get('owner') or '')
        filename = str(doc.get('filename') or '')
        if not owner or not filename or owner == 'chatlogs' \
                or (owner, filename) in handled:
            continue
        text = await _document_text(services, owner, filename, files_dir)
        if text is None:
            missing += 1
            continue
        if await services.files_rag.process_text(
                text, user_id=owner, filename=filename):
            reindexed += 1
        else:
            failed += 1
            logger.error('Could not reindex %s/%s', owner, filename)
    return reindexed, missing, failed


async def reindex_if_embeddings_changed(services: Services,
                                        files_dir: str = './data/files') -> None:
    '''
    Vectors from different embedding models are incompatible. Track the
    configured embeddings identity in the DB; when it changes, drop the
    chunks and re-embed every registered file from its stored original.
    '''
    if services.files_rag is None:
        return
    fingerprint = embeddings_fingerprint(services.cfg)
    stored = await services.db.get_meta('embeddings_fingerprint')
    if stored == fingerprint:
        return
    if stored is None and await services.files_rag.count() == 0:
        await services.db.set_meta('embeddings_fingerprint', fingerprint)
        return

    logger.warning('Embeddings changed (%s -> %s); reindexing all files...',
                   stored, fingerprint)
    print('Embeddings model changed — reindexing all uploaded files, please wait...')
    # Keep the document registry: it points at originals stored in S3/GridFS
    # and is needed to read them back for re-embedding.
    await services.db.delete_chunks({})
    reindexed, missing, failed = await reindex_registered_documents(
        services, files_dir)
    await services.db.set_meta('embeddings_fingerprint', fingerprint)
    logger.warning('Reindexing done: %s ok, %s missing, %s failed',
                   reindexed, missing, failed)
    print(f'Reindexing done: {reindexed} ok, {missing} missing, {failed} failed')


async def ingest_common_files(services: Services) -> None:
    '''Index common documents stored in GridFS (and bootstrap local files from
    ./data/files/common on first start). Nothing here needs a persistent disk.'''
    if services.files_rag is None:
        return
    known = {f['filename']: f for f in await services.db.list_files(COMMON_USER)}
    if os.path.isdir(COMMON_FILES_DIR):
        for name in sorted(os.listdir(COMMON_FILES_DIR)):
            path = os.path.join(COMMON_FILES_DIR, name)
            if not os.path.isfile(path) or name in known:
                continue
            try:
                with open(path, 'rb') as f:
                    data = f.read()
            except OSError:
                logger.exception('Could not read common file %s', name)
                continue
            await services.db.put_document(COMMON_USER, name, data, source='common')
            known[name] = {'filename': name, 'summary': None, 'processed': False}
    for name, entry in known.items():
        if entry.get('processed'):
            continue
        blob = await services.db.get_document(COMMON_USER, name)
        if blob is None:
            logger.error('Common file %s has no stored original', name)
            continue
        text = await services.files_proc.convert_bytes_to_text(blob, name)
        if text is None:
            logger.error('Could not convert common file %s to text', name)
            continue
        processed = await services.files_rag.process_text(
            text, user_id=COMMON_USER, filename=name)
        if not processed:
            logger.error('Could not process common file %s into the RAG dataset', name)
            continue
        summary = ((await services.chat.summarize_text(text[:4096]) or '')
                   if services.chat is not None else '')
        await services.db.upsert_file(COMMON_USER, name, summary, True)
        logger.info('Common file %s was processed into the RAG dataset', name)


class ErrorNotifier:
    '''Global PTB error handler: log everything, tell the user something went
    wrong, and notify the admin (throttled so an error storm does not flood).'''

    THROTTLE_SECONDS = 300

    def __init__(self, admin_id: int | None = None,
                 admin_ids: list[int] | None = None):
        self.admin_id = admin_id
        self.admin_ids = list(dict.fromkeys(
            admin_ids if admin_ids is not None else
            ([admin_id] if admin_id is not None else [])))
        self._last_sent: dict[str, float] = {}

    def _should_notify(self, key: str) -> bool:
        import time
        now = time.time()
        last = self._last_sent.get(key)
        if last is not None and now - last < self.THROTTLE_SECONDS:
            return False
        self._last_sent[key] = now
        return True

    async def __call__(self, update, context) -> None:
        error = context.error
        # Full traceback: safe_error_text alone hid WHERE a handler crashed
        # (e.g. None.text on an edited message), making live diagnosis guesswork.
        logger.exception('Unhandled error in handler: %s', safe_error_text(error))
        message = getattr(update, 'effective_message', None)
        if message is not None:
            try:
                await message.reply_text('Sorry, something went wrong. '
                                         'The administrator has been notified.')
            except Exception:
                pass
        if not self.admin_ids:
            return
        key = safe_error_text(error)
        if not self._should_notify(key):
            return
        user = getattr(update, 'effective_user', None)
        text = (f'⚠️ Bot error\n'
                f'User: {user.id if user else "?"}\n'
                f'{key}')
        for admin_id in self.admin_ids:
            try:
                await context.bot.send_message(chat_id=admin_id, text=text)
            except Exception:
                logger.exception('Could not notify an administrator about an error')


class ConnectionWatchdog:
    '''
    Liveness for the Telegram connection.

    Every heartbeat_seconds it pings the Bot API and rewrites the heartbeat file
    the container HEALTHCHECK reads. If the API stays unreachable for
    watchdog_seconds it stops polling and asks run() for a full reconnect —
    python-telegram-bot retries getUpdates forever, but a proxy that dropped the
    underlying connections is only really fixed by rebuilding the HTTP clients.
    '''

    def __init__(self, net: TelegramNetworkConfig, path: str = HEARTBEAT_PATH):
        self.net = net
        self.path = path
        self.restart_requested = False
        self._task: asyncio.Task | None = None
        self._last_ok = 0.0
        self._failures = 0

    def start(self, application: Application) -> None:
        self.restart_requested = False
        self._last_ok = time.time()
        self._failures = 0
        write_heartbeat(self.path, ok=True, last_ok=self._last_ok)
        self._task = asyncio.create_task(self._loop(application))

    async def stop(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task
        self._task = None

    async def _loop(self, application: Application) -> None:
        while True:
            await asyncio.sleep(self.net.heartbeat_seconds)
            error = await self._probe(application)
            ok = error is None
            now = time.time()
            if ok:
                if self._failures:
                    logger.warning(f'Telegram API is reachable again after '
                                   f'{self._failures} failed probe(s)')
                self._failures = 0
                self._last_ok = now
            else:
                self._failures += 1
                # an outage can last hours; report it without filling the log
                if self._failures == 1 or self._failures % 10 == 0:
                    logger.warning(f'Telegram API probe failed '
                                   f'({self._failures} in a row): {error}')
            write_heartbeat(self.path, ok=ok, last_ok=self._last_ok, now=now)
            if ok or not self.net.watchdog_seconds:
                continue
            down_for = now - self._last_ok
            if down_for >= self.net.watchdog_seconds:
                logger.critical(f'Telegram API unreachable for {down_for:.0f}s — '
                                f'reconnecting from scratch')
                self.restart_requested = True
                application.stop_running()
                return

    async def _probe(self, application: Application) -> str | None:
        '''Ping the Bot API; returns None on success or a description of the failure.'''
        limit = self.net.connect_timeout + self.net.read_timeout + 5
        try:
            if sys.version_info >= (3, 11):
                # asyncio.timeout propagates cancellation reliably; wait_for
                # can swallow it when the awaited call finishes immediately.
                async with asyncio.timeout(limit):
                    await application.bot.get_me()
            else:
                await asyncio.wait_for(application.bot.get_me(), timeout=limit)
            return None
        except asyncio.CancelledError:
            raise
        except Exception as e:
            return f'{type(e).__name__}: {e}'


def bot_commands(cfg: AppConfig) -> list[tuple[str, str]]:
    '''Commands shown in the Telegram command menu (set_my_commands).
    
    Customer-facing commands only: /start, /help, /websearch.
    Management commands remain available via dashboard and direct invocation.
    '''
    return [
        ('start', 'Start the bot'),
        ('help', 'Show help'),
        ('websearch', 'Search the web'),
    ]


async def telegram_menu(cfg: AppConfig, db: Database) -> list[tuple[str, str]]:
    '''Customer-facing command menu: /start, /help, /websearch only.

    Management commands remain available via dashboard and direct invocation,
    but are not exposed in the Telegram command menu for regular users.
    '''
    return bot_commands(cfg)


def configured_admin_ids(cfg: AppConfig) -> list[int]:
    '''Configured admin Telegram user ids (admin_id plus admin_ids).'''
    ids: list[int] = []
    for value in (cfg.telegram.admin_id, *(cfg.telegram.admin_ids or [])):
        try:
            admin_id = int(value)
        except (TypeError, ValueError):
            continue
        if admin_id > 0 and admin_id not in ids:
            ids.append(admin_id)
    return ids


async def set_command_menu(bot, cfg: AppConfig, db: Database) -> None:
    '''Send the command menu to admins only.

    The default scope gets an empty menu, so regular users see no command
    list at all; each administrator — configured admin ids plus the
    global owners stored in MongoDB — gets the /start, /help and
    /websearch menu scoped to their own chat.
    '''
    commands = await telegram_menu(cfg, db)
    await bot.set_my_commands([], scope=BotCommandScopeDefault())
    recipients = list(configured_admin_ids(cfg))
    try:
        from sirchatalot.groups import GroupStore
        for owner_id in (await GroupStore(db).global_owners()).keys():
            try:
                owner_int = int(owner_id)
            except (TypeError, ValueError):
                continue
            if owner_int > 0 and owner_int not in recipients:
                recipients.append(owner_int)
    except Exception:
        logger.debug('Could not load global owners for command menu',
                     exc_info=True)
    for admin_id in recipients:
        await bot.set_my_commands(commands,
                                  scope=BotCommandScopeChat(chat_id=admin_id))


def register_handlers(application: Application) -> None:
    # UpdateType.MESSAGE everywhere: edited messages must not re-trigger
    # handlers (update.message is None for them; see MessageHandlers below).
    new_only = filters.UpdateType.MESSAGE
    application.add_handler(CommandHandler('start', handlers.start, filters=new_only))
    application.add_handler(CommandHandler('help', handlers.help_command, filters=new_only))
    application.add_handler(CommandHandler('retry', handlers.retry_command, filters=new_only))
    application.add_handler(CommandHandler('undo', handlers.undo_command, filters=new_only))
    application.add_handler(CommandHandler('delete', handlers.delete_command, filters=new_only))
    application.add_handler(CommandHandler('statistics', handlers.statistics_command, filters=new_only))
    application.add_handler(CommandHandler('limit', handlers.limit_command, filters=new_only))
    application.add_handler(CommandHandler('style', handlers.style_command, filters=new_only))
    application.add_handler(CommandHandler('model', handlers.model_command, filters=new_only))
    application.add_handler(CommandHandler('imagine', handlers.imagine_command, filters=new_only))
    application.add_handler(CommandHandler('listfiles', handlers.list_files_command, filters=new_only))
    application.add_handler(CommandHandler('deletefiles', handlers.delete_files_command, filters=new_only))
    application.add_handler(CommandHandler('memory', handlers.memory_command, filters=new_only))
    application.add_handler(CommandHandler('tools', handlers.tools_command, filters=new_only))

    for name in ('pdf', 'document', 'details', 'websearch', 'panel', 'stop',
                 'learn', 'assigngroup', 'unassigngroup', 'assign',
                 'verifygroup', 'owners', 'fullmemory', 'memoryusers',
                 'webtoken', 'accept', 'registergroup', 'mygroups',
                 'grouppanel', 'groupset'):
        application.add_handler(
            CommandHandler(name, handlers.command_handler(name), filters=new_only))

    application.add_handler(ChatMemberHandler(
        handlers.chat_member, ChatMemberHandler.CHAT_MEMBER))
    # The bot's own join/promotion events arrive as my_chat_member updates.
    application.add_handler(ChatMemberHandler(
        handlers.chat_member, ChatMemberHandler.MY_CHAT_MEMBER))
    application.add_handler(MessageHandler(
        filters.UpdateType.MESSAGE & filters.StatusUpdate.MIGRATE,
        handlers.group_migrated))
    application.add_handler(MessageHandler(
        filters.UpdateType.MESSAGE & filters.StatusUpdate.NEW_CHAT_MEMBERS,
        handlers.group_new_members))

    application.add_handler(CallbackQueryHandler(handlers.model_button, pattern=r'^model:'))
    application.add_handler(CallbackQueryHandler(handlers.style_button, pattern=r'^style:'))
    application.add_handler(CallbackQueryHandler(handlers.memory_button, pattern=r'^memory:'))
    application.add_handler(CallbackQueryHandler(handlers.tools_button, pattern=r'^tools:'))
    application.add_handler(CallbackQueryHandler(handlers.files_button, pattern=r'^files:'))
    application.add_handler(CallbackQueryHandler(handlers.teach_button, pattern=r'^teach_(save|cancel):'))
    application.add_handler(CallbackQueryHandler(handlers.tool_approval_button, pattern=r'^tool_(approve|deny):'))

    # UpdateType.MESSAGE: only brand-new messages. PTB's MessageHandler
    # otherwise matches edited messages / channel posts via
    # effective_message while update.message is None — handlers then crash
    # on None.text (seen live when a photo caption was edited in a group).
    application.add_handler(MessageHandler(
        filters.UpdateType.MESSAGE & filters.TEXT & ~filters.COMMAND,
        handlers.answer))
    application.add_handler(MessageHandler(
        filters.UpdateType.MESSAGE
        & (filters.VOICE | filters.VIDEO | filters.VIDEO_NOTE),
        handlers.answer_voice_or_video))
    application.add_handler(MessageHandler(
        filters.UpdateType.MESSAGE & filters.PHOTO, handlers.process_image))
    application.add_handler(MessageHandler(
        filters.UpdateType.MESSAGE & DOCUMENT_FILTER, handlers.downloader))
    # Edited messages must not re-trigger replies, but moderation still
    # applies: editing a clean message into a scam/abuse message would
    # otherwise bypass link/abuse/fraud removal entirely.
    application.add_handler(MessageHandler(
        filters.UpdateType.EDITED_MESSAGE, handlers.moderate_edited_message))


class _EarlyApplication:
    '''Stand-in for the PTB Application while the dashboard boots early.

    The dashboard is started on the bot's own event loop BEFORE db.connect()
    and build_application() so Render's deploy health check sees an open port
    within seconds. PyMongo's AsyncMongoClient is bound to the event loop
    that created it, so a separate dashboard thread/loop could not share the
    Database or the services built on it ("Cannot use AsyncMongoClient in
    different event loop"). This proxy keeps the dashboard and bot on ONE
    loop: bot_data is the SAME dict PTB later uses, and bind() forwards bot
    access, task creation and stop_running to the real Application.'''

    def __init__(self, bot_data: dict):
        self.bot_data = bot_data
        self.bot = None
        self._application = None

    def bind(self, application: Application) -> None:
        self._application = application
        self.bot = getattr(application, 'bot', None)
        self.bot_data = application.bot_data

    def create_task(self, coroutine, *args, **kwargs):
        if self._application is not None:
            return self._application.create_task(coroutine, *args, **kwargs)
        return asyncio.get_running_loop().create_task(coroutine)

    def stop_running(self) -> None:
        if self._application is None:
            raise RuntimeError('Application is not running yet')
        self._application.stop_running()


def build_application(cfg: AppConfig, db: Database,
                      watchdog: ConnectionWatchdog,
                      shared_bot_data: dict | None = None,
                      early_app: _EarlyApplication | None = None,
                      dashboard: 'DashboardServer | None' = None,
                      bot_manager=None, enable_dashboard: bool = True) -> Application:
    '''Build a ready-to-poll Application. Called again on every reconnect, so
    everything bound to the event loop (HTTP clients, DB, MCP) is created here
    and torn down in post_shutdown.'''
    mcp_manager = None
    dashboard_server = None
    scheduler = None
    learning_service = None

    async def post_init(application: Application) -> None:
        nonlocal mcp_manager, scheduler, learning_service
        # Dashboard FIRST: Render's deploy health check needs the port
        # listening within ~30-60s of process start. Previously the
        # port only opened after db.connect() + apply_overrides() +
        # load_overrides() (three cross-ocean Mongo round-trips), so a
        # slow/throttled DB at boot made Render mark the deploy failed
        # and roll back to the old version ("No open ports detected").
        # Handlers that need services already tolerate services=None
        # (they return "starting" errors), so opening the port early is
        # safe; settings/services still come up right after.
        if dashboard_server is not None:
            await dashboard_server.start()
        await db.connect()
        # persisted dashboard settings must be applied before services exist
        await apply_overrides(cfg, db)
        # Persona, identity and styles are configured in MongoDB via the
        # dashboard. Never import a static identity or style prompt from YAML.
        legacy = await load_overrides(db)
        legacy_chat = legacy.get('chat')
        if isinstance(legacy_chat, dict) and 'system_message' in legacy_chat:
            legacy_chat.pop('system_message', None)
            if legacy_chat:
                legacy['chat'] = legacy_chat
            else:
                legacy.pop('chat', None)
            await save_overrides(db, legacy)
        services = build_services(cfg, db)
        services.chat.bot = application.bot
        services.chat.groups = services.groups
        services.chat.center = services.commands
        application.bot_data['services'] = services
        from sirchatalot.mcp_client import MCPManager
        from sirchatalot.tools import registry as tool_registry
        mcp_manager = MCPManager(db, tool_registry)
        await mcp_manager.start()
        services.mcp_manager = mcp_manager
        application.bot_data['mcp_manager'] = mcp_manager
        try:
            await set_command_menu(application.bot, cfg, db)
        except Exception:
            logger.exception('Could not set the bot command menu')
        # Privacy Mode decides which group messages Telegram delivers at
        # all: with it ON (the BotFather default) the bot only receives
        # commands, @mentions, replies and service messages — ordinary
        # group chatter never reaches any handler, so group_mode
        # 'all'/'all_except_admins' silently looks broken in non-admin
        # groups. There is no Bot API call to change this; surface it
        # loudly at startup instead of failing silently per message.
        try:
            me = await application.bot.get_me()
            if me is not None and not getattr(
                    me, 'can_read_all_group_messages', True):
                logger.warning(
                    'Telegram Privacy Mode is ON for @%s '
                    '(can_read_all_group_messages=False): in groups this '
                    'bot only receives commands, @mentions and replies '
                    'unless it is a group admin — plain group messages '
                    'never arrive, so group_mode all/all_except_admins '
                    'cannot answer them. Fix: BotFather /setprivacy -> '
                    'Disable for this bot, or make the bot a group '
                    'admin in each group.', me.username)
        except Exception:
            logger.debug('Could not check group privacy mode', exc_info=True)
        await reindex_if_embeddings_changed(services)
        await ingest_common_files(services)
        from sirchatalot.broadcasts import ScheduleService
        from sirchatalot.model_registry import summary_engine
        try:
            templates_coll = db.collection('broadcast_templates')
        except Exception:
            templates_coll = None
        scheduler = ScheduleService(db, services.groups, application.bot,
                                    admin_id=cfg.telegram.admin_id,
                                    engine=summary_engine(services.registry),
                                    web_search=services.web_search,
                                    templates_coll=templates_coll)
        application.bot_data['scheduler'] = scheduler
        scheduler.start()
        learning_service = getattr(services, 'learning', None)
        if learning_service is not None:
            learning_service.start()
        watchdog.start(application)

    async def post_shutdown(application: Application) -> None:
        await watchdog.stop()
        if learning_service is not None:
            await learning_service.stop()
        if scheduler is not None:
            await scheduler.stop()
        if dashboard_server is not None:
            await dashboard_server.stop()
        if mcp_manager is not None:
            await mcp_manager.stop()
        await db.close()

    net = cfg.telegram.network
    builder = (Application.builder()
               .token(cfg.telegram.token)
               .connect_timeout(net.connect_timeout)
               .read_timeout(net.read_timeout)
               .write_timeout(net.write_timeout)
               .pool_timeout(net.pool_timeout)
               .connection_pool_size(net.connection_pool_size)
               # getUpdates gets its own client: PTB defaults it to a single
               # connection with a 1s pool timeout, which a proxy easily exhausts
               .get_updates_connect_timeout(net.connect_timeout)
               .get_updates_read_timeout(net.read_timeout)
               .get_updates_write_timeout(net.write_timeout)
               .get_updates_pool_timeout(net.pool_timeout)
               .get_updates_connection_pool_size(net.get_updates_pool_size)
               .post_init(post_init)
               .post_shutdown(post_shutdown))
    if cfg.proxies.telegram:
        builder = (builder.proxy(cfg.proxies.telegram)
                   .get_updates_proxy(cfg.proxies.telegram))
    application = builder.build()
    if shared_bot_data is not None:
        # The early dashboard reads services/scheduler from
        # this dict; keep it the SAME object PTB writes into later.
        application.bot_data = shared_bot_data
    if early_app is not None:
        early_app.bind(application)
    dashboard_server = dashboard or (
        DashboardServer(db, cfg, early_app if early_app is not None else application,
                        bot_manager=bot_manager) if enable_dashboard else None)
    register_handlers(application)
    error_notifier = ErrorNotifier(cfg.telegram.admin_id, cfg.telegram.admin_ids)
    application.bot_data['error_notifier'] = error_notifier
    application.bot_data['watchdog'] = watchdog
    application.add_error_handler(error_notifier)
    return application


# backoff between reconnects; the last value repeats
RESTART_DELAYS = (5, 15, 30, 60, 120)
# a run that lasted this long counts as healthy: the next failure starts over
RESTART_BACKOFF_RESET = 300


def run() -> None:
    try:
        cfg = load_config()
    except ConfigError as e:
        print(e, file=sys.stderr)
        sys.exit(1)
    setup_logging(cfg.logging.level)
    logger.info('***** Starting chatbot... *****')
    print('***** Starting chatbot... *****')
    print(f'Models: {", ".join(m.name for m in cfg.models)} (default: {cfg.default_model})')
    if cfg.fallback_chain:
        print(f'Fallback chain: {" -> ".join(cfg.fallback_chain)}')
    if cfg.telegram.access_codes:
        print(f'Access codes are set ({len(cfg.telegram.access_codes)}); '
              f'the bot is whitelist-only.')
    else:
        print('No access codes set. The bot is available to everyone.')

    net = cfg.telegram.network
    watchdog = ConnectionWatchdog(net)
    db = Database()
    attempt = 0
    # Multi-bot manager: hosts the primary bot plus every additional bot
    # created from the dashboard (own Application + own Mongo database).
    from sirchatalot.multi_bot import BotManager

    bot_manager = BotManager(db, cfg, None, db)

    # --- Early dashboard (same event loop as the bot) ---------------
    # Render's deploy health check requires the port to be listening
    # within ~60s of process start. The normal boot path
    # (db.connect() -> apply_overrides() -> build_application ->
    # post_init -> dashboard.start()) can take minutes when MongoDB
    # is cold/slow cross-ocean, which made Render report "No open
    # ports detected" and roll back every deploy. So the dashboard
    # starts HERE, before db.connect(), on the SAME event loop the bot
    # will use. It must NOT run in a separate thread/loop: PyMongo's
    # AsyncMongoClient is bound to the loop that created it, so any
    # handler touching services/DB from another loop dies with
    # "Cannot use AsyncMongoClient in different event loop".
    # One shared bot_data dict lets dashboard handlers see live
    # services as soon as post_init sets them (until then they degrade
    # gracefully — services=None fallbacks already exist). The same
    # DashboardServer instance is handed to build_application, so
    # post_init's dashboard_server.start() is a no-op (already bound)
    # and post_shutdown stops it before the loop closes.
    early_bot_data: dict = {}

    while True:
        # python-telegram-bot closes its loop on shutdown; a new Application
        # built afterwards would otherwise bind to that closed loop.
        try:
            current_loop = asyncio.get_event_loop()
        except RuntimeError:
            current_loop = None
        if current_loop is None or current_loop.is_closed():
            asyncio.set_event_loop(asyncio.new_event_loop())
        current_loop = asyncio.get_event_loop()
        watchdog._task = None

        early_app = _EarlyApplication(early_bot_data)
        early_dashboard = DashboardServer(db, cfg, early_app, bot_manager=bot_manager)
        try:
            current_loop.run_until_complete(early_dashboard.start())
        except Exception:
            logger.exception('Early dashboard could not start; boot continues')

        try:
            # Load saved Telegram credentials/settings before PTB initializes its Bot.
            current_loop.run_until_complete(db.connect())
            current_loop.run_until_complete(apply_overrides(cfg, db))
            # apply_overrides replaces cfg.telegram.network with a new object;
            # refresh the captured references or persisted dashboard network
            # settings (poll interval/timeout, heartbeat) never take effect
            # for polling or the watchdog.
            net = cfg.telegram.network
            watchdog.net = net
            bot_manager.register_primary(cfg, db, early_app)
        except Exception:
            logger.exception('Could not load saved startup settings from MongoDB')
            try:
                current_loop.run_until_complete(db.close())
            except Exception:
                pass
            try:
                current_loop.run_until_complete(early_dashboard.stop())
            except Exception:
                pass
            delay = RESTART_DELAYS[min(attempt, len(RESTART_DELAYS) - 1)]
            attempt += 1
            time.sleep(delay)
            continue
        if not cfg.telegram.token or cfg.telegram.token.startswith('${'):
            print('Telegram token is missing. Open the dashboard to configure it.', file=sys.stderr)
            event = asyncio.Event()
            early_dashboard.setup_event = event
            print('Token setup mode: open http://127.0.0.1:' +
                  str(os.environ.get('PORT') or os.environ.get('SIRCHATALOT_HEALTH_PORT') or '8090'))
            try:
                current_loop.run_until_complete(event.wait())
            except KeyboardInterrupt:
                raise
            finally:
                try:
                    current_loop.run_until_complete(early_dashboard.stop())
                except Exception:
                    pass
                try:
                    current_loop.run_until_complete(db.close())
                except Exception:
                    pass
            attempt = 0
            continue
        try:
            application = build_application(cfg, db, watchdog,
                                            shared_bot_data=early_bot_data,
                                            early_app=early_app,
                                            dashboard=early_dashboard,
                                            bot_manager=bot_manager)
        except Exception:
            logger.exception('Could not build the application')
            print('Could not build the application, see the log', file=sys.stderr)
            sys.exit(1)

        # Multi-bot: register the real primary Application, seed its
        # registry record (existing bot migration), and restore any
        # additional active bots on the same loop.
        try:
            bot_manager.register_primary(cfg, db, application)
            current_loop.run_until_complete(bot_manager.ensure_primary_bot())
            current_loop.run_until_complete(bot_manager.restore_active_bots())
        except Exception:
            logger.debug('Multi-bot startup restore failed; primary bot continues', exc_info=True)

        started = time.monotonic()
        try:
            # Clear any stale webhook before polling: PTB's run_polling
            # already calls delete_webhook(drop_pending_updates=False),
            # and doing it explicitly here makes a leftover webhook
            # (e.g. from an old deploy) visible in the logs instead of
            # silently swallowing every Telegram update while the
            # dashboard keeps working.
            try:
                current_loop.run_until_complete(
                    application.bot.delete_webhook(drop_pending_updates=False))
            except Exception:
                logger.debug('delete_webhook before polling failed',
                             exc_info=True)
            # bootstrap_retries=-1: keep retrying the initial connection instead
            # of dying when Telegram (or the proxy) is down at startup
            application.run_polling(poll_interval=net.poll_interval,
                                    timeout=int(net.poll_timeout),
                                    allowed_updates=Update.ALL_TYPES,
                                    bootstrap_retries=-1)
        except InvalidToken:
            logger.critical('Invalid Telegram token')
            print('Invalid Telegram token', file=sys.stderr)
            sys.exit(1)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception:
            logger.exception('Polling stopped with an error')
            if time.monotonic() - started > RESTART_BACKOFF_RESET:
                attempt = 0
            delay = RESTART_DELAYS[min(attempt, len(RESTART_DELAYS) - 1)]
            attempt += 1
            logger.warning(f'Restarting the bot in {delay}s')
            print(f'Polling stopped with an error, restarting in {delay}s', file=sys.stderr)
            time.sleep(delay)
            continue
        finally:
            # PTB's post_shutdown normally stops the dashboard on this same
            # loop; this safety net covers paths where run_polling returned
            # without it (e.g. tests with a stub application) so the port is
            # released before the next boot attempt.
            if not current_loop.is_closed() and early_dashboard._runner is not None:
                try:
                    current_loop.run_until_complete(early_dashboard.stop())
                except Exception:
                    pass

        if not watchdog.restart_requested:
            logger.info('***** Bot stopped *****')
            return
        attempt = 0
        logger.warning('Reconnecting to Telegram after a connectivity outage')
        time.sleep(RESTART_DELAYS[0])
