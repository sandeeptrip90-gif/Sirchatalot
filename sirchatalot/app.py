'''
Application wiring: build services from config, register handlers, run polling.
'''

import asyncio
import contextlib
import os
import re
import sys
import time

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
    from sirchatalot.persona import PersonaStore
    persona = PersonaStore(db)
    groups = GroupStore(db)

    chat = ChatManager(cfg, db, registry,
                       image_engine=image_engine, audio_engine=audio_engine,
                       web_search=web_search, url_opener=url_opener,
                       files_rag=files_rag, memory=memory, persona=persona)
    commands = CommandCenter(cfg, db, persona, groups)
    services = Services(cfg=cfg, db=db, registry=registry, chat=chat,
                        files_proc=files_proc, files_rag=files_rag,
                        persona=persona, groups=groups, commands=commands,
                        web_search=web_search, url_opener=url_opener)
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


async def reindex_if_embeddings_changed(services: Services,
                                        files_dir: str = './data/files') -> None:
    '''
    Vectors from different embedding models are incompatible. Track the
    configured embeddings identity in the DB; when it changes, drop the vector
    store and re-embed every registered file from its original in GridFS.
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
    await services.files_rag.reset()
    reindexed = missing = failed = 0
    for owner in await services.db.list_file_owners():
        for entry in await services.db.list_files(owner):
            filename = entry['filename']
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
        logger.error('Unhandled error in handler: %s', safe_error_text(error))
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
        text = (f'⚠️ SirChatalot error\n'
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
    '''Commands shown in the Telegram command menu (set_my_commands).'''
    from sirchatalot.commands import COMMAND_SPECS
    commands = [
        ('start', 'Start the bot'),
        ('help', 'Show help'),
        ('retry', 'Regenerate the last answer'),
        ('undo', 'Remove the last exchange'),
        ('delete', 'Delete chat history'),
        ('model', 'Choose the AI model'),
        ('style', 'Choose a bot style'),
        ('tools', 'Enable/disable AI tools'),
        ('statistics', 'Show usage statistics'),
        ('limit', 'Check your rate limit'),
    ]
    if cfg.memory is not None:
        commands.append(('memory', 'View/clear what the bot remembers'))
    if cfg.image_generation is not None:
        commands.append(('imagine', 'Generate an image'))
    if cfg.files is not None:
        commands.append(('listfiles', 'List your files'))
        commands.append(('deletefiles', 'Delete all your files'))
    known = {name for name, _ in commands}
    for name, spec in COMMAND_SPECS.items():
        if name not in known:
            commands.append((name, spec.description))
    return commands


async def telegram_menu(cfg: AppConfig, db: Database) -> list[tuple[str, str]]:
    '''Menu that respects Command Center enable/disable settings.'''
    from sirchatalot.commands import COMMAND_SPECS
    from sirchatalot.commands import telegram_menu as enabled_menu
    ishani = set(COMMAND_SPECS)
    base = [(n, d) for n, d in bot_commands(cfg) if n not in ishani]
    return base + await enabled_menu(db, cfg)


def register_handlers(application: Application) -> None:
    application.add_handler(CommandHandler('start', handlers.start))
    application.add_handler(CommandHandler('help', handlers.help_command))
    application.add_handler(CommandHandler('retry', handlers.retry_command))
    application.add_handler(CommandHandler('undo', handlers.undo_command))
    application.add_handler(CommandHandler('delete', handlers.delete_command))
    application.add_handler(CommandHandler('statistics', handlers.statistics_command))
    application.add_handler(CommandHandler('limit', handlers.limit_command))
    application.add_handler(CommandHandler('style', handlers.style_command))
    application.add_handler(CommandHandler('model', handlers.model_command))
    application.add_handler(CommandHandler('imagine', handlers.imagine_command))
    application.add_handler(CommandHandler('listfiles', handlers.list_files_command))
    application.add_handler(CommandHandler('deletefiles', handlers.delete_files_command))
    application.add_handler(CommandHandler('memory', handlers.memory_command))
    application.add_handler(CommandHandler('tools', handlers.tools_command))

    for name in ('pdf', 'document', 'details', 'search', 'panel', 'stop',
                 'learn', 'assigngroup', 'unassigngroup', 'assign',
                 'verifygroup', 'owners', 'fullmemory', 'memoryusers',
                 'webtoken', 'accept', 'registergroup', 'mygroups',
                 'grouppanel', 'groupset'):
        application.add_handler(
            CommandHandler(name, handlers.command_handler(name)))

    application.add_handler(ChatMemberHandler(
        handlers.chat_member, ChatMemberHandler.CHAT_MEMBER))

    application.add_handler(CallbackQueryHandler(handlers.model_button, pattern=r'^model:'))
    application.add_handler(CallbackQueryHandler(handlers.style_button, pattern=r'^style:'))
    application.add_handler(CallbackQueryHandler(handlers.memory_button, pattern=r'^memory:'))
    application.add_handler(CallbackQueryHandler(handlers.tools_button, pattern=r'^tools:'))
    application.add_handler(CallbackQueryHandler(handlers.files_button, pattern=r'^files:'))

    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handlers.answer))
    application.add_handler(MessageHandler(
        filters.VOICE | filters.VIDEO | filters.VIDEO_NOTE, handlers.answer_voice_or_video))
    application.add_handler(MessageHandler(filters.PHOTO, handlers.process_image))
    application.add_handler(MessageHandler(DOCUMENT_FILTER, handlers.downloader))


def build_application(cfg: AppConfig, db: Database,
                      watchdog: ConnectionWatchdog) -> Application:
    '''Build a ready-to-poll Application. Called again on every reconnect, so
    everything bound to the event loop (HTTP clients, DB, MCP) is created here
    and torn down in post_shutdown.'''
    mcp_manager = None
    dashboard_server = None
    scheduler = None

    async def post_init(application: Application) -> None:
        nonlocal mcp_manager, scheduler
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
        application.bot_data['services'] = services
        await dashboard_server.start()
        from sirchatalot.mcp_client import MCPManager
        from sirchatalot.tools import registry as tool_registry
        mcp_manager = MCPManager(db, tool_registry)
        await mcp_manager.start()
        services.mcp_manager = mcp_manager
        application.bot_data['mcp_manager'] = mcp_manager
        try:
            await application.bot.set_my_commands(await telegram_menu(cfg, db))
        except Exception:
            logger.exception('Could not set the bot command menu')
        await reindex_if_embeddings_changed(services)
        await ingest_common_files(services)
        from sirchatalot.broadcasts import ScheduleService
        scheduler = ScheduleService(db, services.groups, application.bot)
        application.bot_data['scheduler'] = scheduler
        scheduler.start()
        watchdog.start(application)

    async def post_shutdown(application: Application) -> None:
        await watchdog.stop()
        if scheduler is not None:
            await scheduler.stop()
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
    dashboard_server = DashboardServer(db, cfg, application)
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

    while True:
        # python-telegram-bot closes its loop on shutdown; a new Application
        # built afterwards would otherwise bind to that closed loop.
        try:
            current_loop = asyncio.get_event_loop()
        except RuntimeError:
            current_loop = None
        if current_loop is None or current_loop.is_closed():
            asyncio.set_event_loop(asyncio.new_event_loop())
        watchdog._task = None
        try:
            # Load saved Telegram credentials/settings before PTB initializes its Bot.
            current_loop = asyncio.get_event_loop()
            current_loop.run_until_complete(db.connect())
            current_loop.run_until_complete(apply_overrides(cfg, db))
        except Exception:
            logger.exception('Could not load saved startup settings from MongoDB')
            try:
                current_loop.run_until_complete(db.close())
            except Exception:
                pass
            delay = RESTART_DELAYS[min(attempt, len(RESTART_DELAYS) - 1)]
            attempt += 1
            time.sleep(delay)
            continue
        if not cfg.telegram.token or cfg.telegram.token.startswith('${'):
            print('Telegram token is missing. Open the dashboard to configure it.', file=sys.stderr)
            async def setup_dashboard():
                event = asyncio.Event()
                class SetupApplication:
                    bot_data = {}
                dashboard = DashboardServer(db, cfg, SetupApplication(), setup_event=event)
                await dashboard.start()
                print('Token setup mode: open http://127.0.0.1:' +
                      str(os.environ.get('PORT') or os.environ.get('SIRCHATALOT_HEALTH_PORT') or '8090'))
                try:
                    await event.wait()
                finally:
                    await dashboard.stop()
                    await db.close()
            try:
                current_loop.run_until_complete(setup_dashboard())
            except KeyboardInterrupt:
                raise
            attempt = 0
            continue
        try:
            application = build_application(cfg, db, watchdog)
        except Exception:
            logger.exception('Could not build the application')
            print('Could not build the application, see the log', file=sys.stderr)
            sys.exit(1)

        started = time.monotonic()
        try:
            # bootstrap_retries=-1: keep retrying the initial connection instead
            # of dying when Telegram (or the proxy) is down at startup
            application.run_polling(poll_interval=net.poll_interval,
                                    timeout=int(net.poll_timeout),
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

        if not watchdog.restart_requested:
            logger.info('***** Bot stopped *****')
            return
        attempt = 0
        logger.warning('Reconnecting to Telegram after a connectivity outage')
        time.sleep(RESTART_DELAYS[0])
