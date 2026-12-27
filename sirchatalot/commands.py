'''
Shared command registry, permission checks, executor, audit log and the
Telegram/dashboard adapters for the 22 built-in commands.

Telegram handlers and the dashboard call the *same* ``CommandCenter.execute``
method, so there is exactly one implementation of every command. Command
settings (enabled flag, description, usage, narrowed roles, per-command config)
are persisted in MongoDB and survive restarts.
'''

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from io import BytesIO

from sirchatalot.db import Database
from sirchatalot.groups import GroupStore, DEFAULT_GROUP_SETTINGS
from sirchatalot.logging_setup import get_logger
from sirchatalot.persona import PersonaStore

logger = get_logger('commands')

COMMAND_SETTINGS_KEY = 'command_settings'
INVITATION_TTL_DAYS = 7
WEB_TOKEN_TTL_DAYS = 30

ROLE_USER = 'user'
ROLE_GROUP_OWNER = 'group_owner'
ROLE_MASTER = 'master'
ROLE_RANK = {ROLE_USER: 0, ROLE_GROUP_OWNER: 1, ROLE_MASTER: 2}
ROLE_LABELS = {
    ROLE_USER: 'User',
    ROLE_GROUP_OWNER: 'Group Owner',
    ROLE_MASTER: 'Master Owner',
}


@dataclass(frozen=True)
class CommandSpec:
    name: str
    description: str
    usage: str
    category: str
    scope: str                       # private | group | both
    mandatory_roles: tuple[str, ...]
    sensitive: bool = False
    args: tuple[str, ...] = ()
    args_help: str = ''
    default_config: dict = field(default_factory=dict)


COMMAND_SPECS: dict[str, CommandSpec] = {spec.name: spec for spec in (
    CommandSpec('start', 'Start the bot and show the welcome message', '/start [payload]',
                'Basics', 'both', (ROLE_USER, ROLE_GROUP_OWNER, ROLE_MASTER),
                args=('payload',), args_help='Optional deep-link payload (e.g. join_...)'),
    # Only /start (open the chat) and /accept (one-time invite token)
    # remain available to regular users. Every other command is
    # admin-only: configured admins, the master owner and group owners.
    # Regular users simply chat; their behaviour, tools and documents
    # are controlled from the dashboard.
    CommandSpec('help', 'Show the commands available to you', '/help',
                'Basics', 'both', (ROLE_GROUP_OWNER, ROLE_MASTER)),
    CommandSpec('pdf', 'Send a configured PDF/document', '/pdf [filename]',
                'Documents', 'both', (ROLE_GROUP_OWNER, ROLE_MASTER),
                args=('filename',), args_help='Leave empty to use the default document'),
    CommandSpec('document', 'Send a configured document', '/document [filename]',
                'Documents', 'both', (ROLE_GROUP_OWNER, ROLE_MASTER),
                args=('filename',), args_help='Leave empty to use the default document'),
    CommandSpec('details', 'Show configured details, notes and documents',
                '/details [filename]', 'Documents', 'both',
                (ROLE_GROUP_OWNER, ROLE_MASTER),
                args=('filename',)),
    CommandSpec('websearch', 'Search the web', '/websearch <query>',
                'Tools', 'both', (ROLE_GROUP_OWNER, ROLE_MASTER),
                args=('query',), args_help='What to search for'),
    CommandSpec('panel', 'Show the admin panel summary', '/panel',
                'Admin', 'both', (ROLE_GROUP_OWNER, ROLE_MASTER)),
    CommandSpec('stop', 'Pause the bot (resume with /start)', '/stop confirm',
                'Admin', 'both', (ROLE_MASTER,), sensitive=True),
    CommandSpec('learn', 'Add, view, update or forget lessons', '/learn <instruction>',
                'Persona', 'both', (ROLE_MASTER,), args=('instruction',),
                args_help='A lesson, "what have you learned?", "forget last lesson", '
                          '"forget all", "replace X with Y", "no links please"'),
    CommandSpec('assigngroup', 'Assign a group to an operator',
                '/assigngroup <user_id> [group_id]', 'Groups', 'both',
                (ROLE_MASTER,), sensitive=True,
                args=('user_id', 'group_id')),
    CommandSpec('unassigngroup', 'Remove a group assignment',
                '/unassigngroup [group_id]', 'Groups', 'both', (ROLE_MASTER,),
                sensitive=True, args=('group_id',)),
    CommandSpec('assign', 'Invite a Group Owner (one-time token)',
                '/assign <user_id|@username> [group_id]', 'Groups', 'both',
                (ROLE_MASTER,), sensitive=True,
                args=('user_id_or_username', 'group_id')),
    CommandSpec('verifygroup', 'Verify a registered group',
                '/verifygroup <group_id>', 'Groups', 'both', (ROLE_MASTER,),
                sensitive=True, args=('group_id',)),
    CommandSpec('owners', 'List owners and pending invitations', '/owners',
                'Groups', 'both', (ROLE_MASTER,)),
    CommandSpec('fullmemory', 'Enable/disable full memory for a user',
                '/fullmemory <user_id> [on|off]', 'Memory', 'both',
                (ROLE_MASTER,), sensitive=True, args=('user_id', 'state')),
    CommandSpec('memoryusers', 'List full-memory trusted users', '/memoryusers',
                'Memory', 'both', (ROLE_MASTER,)),
    CommandSpec('webtoken', 'Issue a scoped dashboard token (private chat)',
                '/webtoken', 'Security', 'private', (ROLE_GROUP_OWNER, ROLE_MASTER),
                sensitive=True),
    CommandSpec('accept', 'Accept a Group Owner invitation',
                '/accept <token>', 'Groups', 'private',
                (ROLE_USER, ROLE_GROUP_OWNER, ROLE_MASTER), args=('token',)),
    CommandSpec('registergroup', 'Register the current group',
                '/registergroup [name]', 'Groups', 'group',
                (ROLE_GROUP_OWNER, ROLE_MASTER), args=('name',)),
    CommandSpec('mygroups', 'List your groups', '/mygroups',
                'Groups', 'both', (ROLE_GROUP_OWNER, ROLE_MASTER)),
    CommandSpec('grouppanel', 'Show the groups you manage', '/grouppanel',
                'Groups', 'both', (ROLE_GROUP_OWNER, ROLE_MASTER)),
    CommandSpec('groupset', 'Change one group setting',
                '/groupset <key> <value> [group_id]', 'Groups', 'both',
                (ROLE_GROUP_OWNER, ROLE_MASTER), sensitive=True,
                args=('key', 'value', 'group_id')),
)}


@dataclass
class CommandContext:
    actor_id: int
    actor_name: str = ''
    username: str = ''
    role: str = ROLE_USER
    chat_id: int | None = None
    chat_type: str = 'private'
    args: list[str] = field(default_factory=list)
    text: str = ''
    is_group_admin: bool = False
    confirmed: bool = False
    origin: str = 'dashboard'
    bot: object = None
    reply_to_user_id: int | None = None


@dataclass
class CommandResult:
    ok: bool
    text: str
    command: str = ''
    needs_confirmation: bool = False
    data: dict | None = None
    executed: bool = True


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode('utf-8')).hexdigest()


SECRET_KEYS = ('token', 'token_hash', 'api_key', 'key', 'password', 'secret')
REDACTED = '***'


def _redact_audit(name: str, args: list, text: str, data) -> tuple[list, str]:
    '''Never persist raw one-time tokens / secrets in the audit log.'''
    scrub: list[str] = []
    if isinstance(data, dict):
        for key in SECRET_KEYS:
            value = data.get(key)
            if isinstance(value, str) and value:
                scrub.append(value)
    out_args = list(args)
    if name == 'accept' and out_args:
        # the invitation token is the first argument; it must not be logged
        token = str(out_args[0])
        if token:
            scrub.append(token)
        out_args[0] = REDACTED
    for secret in scrub:
        text = text.replace(secret, REDACTED)
    out_args = [REDACTED if str(a) in scrub else a for a in out_args]
    return out_args, text


def _iso(value) -> str:
    return value.isoformat() if isinstance(value, datetime) else str(value or '')


class CommandCenter:
    def __init__(self, cfg, db: Database, persona: PersonaStore,
                 groups: GroupStore, services=None):
        self.cfg = cfg
        self.db = db
        self.persona = persona
        self.groups = groups
        self.services = services

    # ---- settings ----

    async def _settings(self) -> dict:
        return await self.db.get_setting(COMMAND_SETTINGS_KEY) or {}

    async def get_settings(self, name: str) -> dict:
        spec = COMMAND_SPECS[name]
        stored = (await self._settings()).get(name) or {}
        roles = self.allowed_roles(name, stored.get('roles'))
        return {
            'name': name,
            'enabled': stored.get('enabled', True) is not False,
            'description': str(stored.get('description') or spec.description),
            'usage': str(stored.get('usage') or spec.usage),
            'roles': roles,
            'config': dict(stored.get('config') or spec.default_config),
        }

    def mandatory_roles(self, name: str) -> list[str]:
        return list(COMMAND_SPECS[name].mandatory_roles)

    def allowed_roles(self, name: str, requested=None) -> list[str]:
        '''Permission config can only narrow the mandatory roles, never expand.'''
        mandatory = set(COMMAND_SPECS[name].mandatory_roles)
        if requested is None:
            return sorted(mandatory, key=lambda r: ROLE_RANK[r])
        narrowed = {str(r) for r in requested if str(r) in mandatory}
        if not narrowed:
            return sorted(mandatory, key=lambda r: ROLE_RANK[r])
        return sorted(narrowed, key=lambda r: ROLE_RANK[r])

    async def update_settings(self, name: str, data: dict) -> dict:
        if name not in COMMAND_SPECS:
            raise KeyError(name)
        spec = COMMAND_SPECS[name]
        current = await self.get_settings(name)
        settings = await self._settings()
        entry = dict(settings.get(name) or {})
        if 'enabled' in data:
            entry['enabled'] = bool(data['enabled'])
        if 'description' in data:
            text = str(data['description']).strip()
            entry['description'] = text or spec.description
        if 'usage' in data:
            text = str(data['usage']).strip()
            entry['usage'] = text or spec.usage
        if 'roles' in data:
            entry['roles'] = self.allowed_roles(name, data['roles'])
        if 'config' in data and isinstance(data['config'], dict):
            config = dict(current['config'])
            config.update(data['config'])
            entry['config'] = config
        settings[name] = entry
        await self.db.set_setting(COMMAND_SETTINGS_KEY, settings)
        return await self.get_settings(name)

    async def reset_settings(self, name: str) -> dict:
        settings = await self._settings()
        settings.pop(name, None)
        await self.db.set_setting(COMMAND_SETTINGS_KEY, settings)
        return await self.get_settings(name)

    async def all_view(self, role: str | None = None) -> list[dict]:
        out = []
        for name, spec in COMMAND_SPECS.items():
            settings = await self.get_settings(name)
            if role is not None and role not in settings['roles']:
                continue
            out.append({
                'name': name,
                'description': settings['description'],
                'usage': settings['usage'],
                'category': spec.category,
                'scope': spec.scope,
                'sensitive': spec.sensitive,
                'args': list(spec.args),
                'args_help': spec.args_help,
                'roles': settings['roles'],
                'mandatory_roles': self.mandatory_roles(name),
                'enabled': settings['enabled'],
                'config': settings['config'],
            })
        return out

    async def menu(self, role: str | None = None) -> list[tuple[str, str]]:
        out = []
        for name, spec in COMMAND_SPECS.items():
            settings = await self.get_settings(name)
            if not settings['enabled']:
                continue
            if role is not None and role not in settings['roles']:
                continue
            out.append((name, settings['description']))
        return out

    async def is_enabled(self, name: str) -> bool:
        if name not in COMMAND_SPECS:
            return False
        return (await self.get_settings(name))['enabled']

    # ---- roles ----

    async def role_for(self, user_id: int, chat_id: int | str | None = None) -> str:
        # Every configured admin id (admin_id plus admin_ids) is a master
        # owner — the same set the Telegram command menu is scoped to.
        if int(user_id) in self._admin_ids():
            return ROLE_MASTER
        # The dashboard acts as the operator. When no Telegram admin id is
        # configured at all, its reserved local actors (0 in commands,
        # -999 in the dashboard) are the master owner. Real Telegram user
        # ids are positive, so these never grant a real user rights.
        if not self._admin_ids() and int(user_id) in (0, -999):
            return ROLE_MASTER
        if await self.groups.is_global_owner(user_id):
            return ROLE_GROUP_OWNER
        if await self.groups.is_owner(user_id, chat_id):
            return ROLE_GROUP_OWNER
        if await self.groups.is_owner(user_id):
            return ROLE_GROUP_OWNER
        return ROLE_USER

    def _admin_ids(self) -> set:
        ids = set()
        for value in (self.cfg.telegram.admin_id,
                      *(self.cfg.telegram.admin_ids or [])):
            try:
                if value is not None:
                    ids.add(int(value))
            except (TypeError, ValueError):
                continue
        return ids

    def _is_admin(self, user_id=None, role: str | None = None) -> bool:
        '''Admins only: configured admin ids, master and group owners.'''
        if user_id is not None:
            try:
                if int(user_id) in self._admin_ids():
                    return True
            except (TypeError, ValueError):
                pass
        return role in (ROLE_MASTER, ROLE_GROUP_OWNER)

    # ---- help ----

    async def help_text(self, role: str = ROLE_USER, user_id=None) -> str:
        # The available-commands list is sent to admins only (master and
        # group owners, plus configured admin ids). Regular users get no
        # command list at all — /start and /help stay silent about commands.
        if not self._is_admin(user_id, role):
            return ''
        lines = ['Available commands:']
        last = None
        for item in await self.all_view():
            if role not in item['roles'] or not item['enabled']:
                continue
            if item['category'] != last:
                lines.append(f'\n{item["category"]}:')
                last = item['category']
            lines.append(f'/{item["name"]} - {item["description"]}')
            if item['args']:
                lines.append(f'  Usage: {item["usage"]}')
        return '\n'.join(lines)

    # ---- executor ----

    async def execute(self, name: str, ctx: CommandContext) -> CommandResult:
        name = str(name or '').strip().lower()
        if name not in COMMAND_SPECS:
            return CommandResult(False, f'Unknown command: {name}', name)
        spec = COMMAND_SPECS[name]
        settings = await self.get_settings(name)
        if not settings['enabled']:
            return CommandResult(False, f'/{name} is disabled in the Command Center.',
                                 name, executed=False)

        # Roles are always derived from the actor id at execution time. A
        # caller-supplied role (e.g. from a dashboard form) can never grant
        # permissions that the actor does not actually have.
        ctx.role = await self.role_for(ctx.actor_id, ctx.chat_id)
        if ctx.role not in settings['roles']:
            # /help for a regular user is answered with silence: no denial
            # text that advertises the command back at them, and never a
            # command list. Every other denial stays explicit.
            denial = '' if name == 'help' \
                else f'You do not have permission to run /{name}.'
            return CommandResult(False, denial, name, executed=False)

        if spec.scope == 'group' and ctx.chat_type not in ('group', 'supergroup'):
            return CommandResult(False, f'/{name} must be run inside a group.', name,
                                 executed=False)

        if spec.sensitive and not ctx.confirmed:
            return CommandResult(
                False,
                f'/{name} is sensitive. Confirm the action to run it.',
                name, needs_confirmation=True, executed=False)

        handler = getattr(self, f'_cmd_{name}', None)
        if handler is None:
            return CommandResult(False, f'/{name} is not implemented.', name,
                                 executed=False)
        ctx._command_name = name
        try:
            result = await handler(ctx, settings)
        except Exception:
            logger.exception('Command /%s failed', name)
            result = CommandResult(False, f'/{name} failed. See the bot log.', name)
        result.command = name
        await self._audit(ctx, name, settings, result)
        return result

    async def _audit(self, ctx: CommandContext, name: str, settings: dict,
                     result: CommandResult) -> None:
        try:
            args, text = _redact_audit(name, list(ctx.args),
                                       result.text or '', result.data)
            await self.db.add_audit({
                'command': name,
                'actor_id': ctx.actor_id,
                'actor_name': ctx.actor_name,
                'role': ctx.role,
                'chat_id': ctx.chat_id,
                'chat_type': ctx.chat_type,
                'origin': ctx.origin,
                'args': args,
                'ok': result.ok,
                'needs_confirmation': result.needs_confirmation,
                'text': text[:1000],
            })
        except Exception:
            logger.debug('Could not write command audit', exc_info=True)

    # ---- helpers ----

    def _services(self):
        return self.services

    async def _asset_caption(self, filename: str) -> str:
        '''Short caption for a company file: admin caption (control) >
        RAG text first line > tag. Never the raw OCR excerpt.'''
        doc = await self.db.collection('learning_assets').find_one(
            {'filename': filename})
        if not doc:
            return ''
        from sirchatalot.tg.handlers import _asset_caption
        return _asset_caption(doc, filename)

    async def _send_document(self, ctx: CommandContext, owner: str,
                             filename: str, caption: str = '') -> bool:
        if ctx.bot is None or not ctx.chat_id:
            return False
        data = await self.db.get_document(owner, filename)
        if data is None:
            return False
        ext = filename.rsplit('.', 1)[-1].casefold() if '.' in filename else ''
        is_image = ext in ('png', 'jpg', 'jpeg', 'webp', 'gif', 'bmp',
                           'tiff', 'tif', 'heic', 'heif', 'avif', 'ico', 'svg')
        try:
            if is_image:
                try:
                    await ctx.bot.send_photo(chat_id=ctx.chat_id,
                                             photo=BytesIO(data),
                                             caption=caption or None)
                    return True
                except Exception:
                    logger.debug('send_photo failed for %s; sending document',
                                 filename, exc_info=True)
            await ctx.bot.send_document(chat_id=ctx.chat_id,
                                        document=BytesIO(data),
                                        filename=filename,
                                        caption=caption or None)
            return True
        except Exception:
            logger.warning('Could not send document %s', filename, exc_info=True)
            return False

    async def _document_list(self, owner: str) -> list[str]:
        '''Tagged company files (Learning > Company files) only. Knowledge
        base / RAG files are never listed, sent or leaked to users.'''
        docs = [d async for d in self.db.collection('learning_assets').find({})
                .sort('created_at', -1).limit(100)]
        return [str(d.get('filename')) for d in docs if d.get('filename')]

    @staticmethod
    def _join(args, start=0) -> str:
        return ' '.join(str(a) for a in args[start:]).strip()

    @staticmethod
    def _int(value):
        try:
            return int(str(value).strip())
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _flag(value):
        text = str(value or '').strip().casefold()
        if text in ('on', 'enable', 'enabled', 'true', 'yes', '1'):
            return True
        if text in ('off', 'disable', 'disabled', 'false', 'no', '0'):
            return False
        return None

    def _group_arg(self, ctx: CommandContext, index: int):
        '''Read a group id from the arguments, falling back to the chat.'''
        if len(ctx.args) > index and str(ctx.args[index]).strip():
            return str(ctx.args[index]).strip()
        if ctx.chat_type in ('group', 'supergroup') and ctx.chat_id is not None:
            return str(ctx.chat_id)
        return None

    # ---- handlers ----

    async def _private_welcome_on_start(self, ctx: CommandContext):
        '''Configured private welcome for /start in private chat.

        /start is an explicit action, so the welcome is re-sent on every
        /start (unlike regular messages, which get it only once). The
        claim stamp is still recorded on first /start so a later regular
        message does not repeat it.

        Returns:
        - rendered text (str) to use as the /start reply when there is
          no media, or when the media+caption send was not possible;
        - None when the whole welcome was delivered as ONE media
          message with the text as its caption (caller sends nothing else);
        - '' when disabled/unavailable.'''
        if ctx.chat_type != 'private' or ctx.bot is None:
            return ''
        try:
            import html as _html
            import re as _re
            from types import SimpleNamespace

            from sirchatalot import welcome as welcome_mod
            cfg = await welcome_mod.get_private_welcome(self.db)
            if not cfg['enabled'] or not (cfg['text'] or cfg['media']):
                return ''
            parts = (ctx.actor_name or '').split(' ', 1)
            user = SimpleNamespace(
                id=ctx.actor_id,
                first_name=parts[0] if parts else '',
                last_name=parts[1] if len(parts) > 1 else '',
                username=ctx.username or '')
            # Stamp if first time (result ignored: /start always sends).
            await welcome_mod.claim_private_welcome(
                self.db, ctx.actor_id)
            rendered, html_mode = welcome_mod.render_welcome_text(
                cfg['text'], user=user)
            if cfg.get('media') and len(rendered) <= 1024:
                # One attached message: media with the welcome as caption.
                sent = await welcome_mod.send_media(
                    ctx.bot, ctx.actor_id, cfg['media'], caption=rendered,
                    parse_mode='HTML' if html_mode else None)
                if isinstance(sent, str) and sent:
                    await welcome_mod.remember_private_media_file_id(
                        self.db, sent)
                if sent:
                    return None
            elif cfg.get('media'):
                # Caption too long for Telegram: media first, then the
                # full text as the /start reply (only possible split).
                sent = await welcome_mod.send_media(ctx.bot, ctx.actor_id,
                                                    cfg['media'])
                if isinstance(sent, str) and sent:
                    await welcome_mod.remember_private_media_file_id(
                        self.db, sent)
            if html_mode:
                # The /start reply path sends plain text; strip tags so
                # mentions render as readable names instead of raw HTML.
                rendered = _html.unescape(_re.sub(r'<[^>]+>', '', rendered))
            return rendered.strip()
        except Exception:
            logger.debug('Private welcome on /start failed', exc_info=True)
            return ''

    async def _cmd_start(self, ctx: CommandContext, settings: dict) -> CommandResult:
        await self.db.set_meta('bot_paused', '0')
        payload = (ctx.args[0] if ctx.args else '').strip()
        persona = await self.persona.get_persona()
        bot_name = persona.get('name') or 'the bot'
        if payload.startswith('join_'):
            text = await self.persona.render_message(
                'dm_welcome', name=ctx.actor_name, bot_name=bot_name)
            return CommandResult(True, text)
        welcome_result = await self._private_welcome_on_start(ctx)
        if welcome_result is None:
            # Welcome already delivered as one media+caption message.
            return CommandResult(True, '')
        text = welcome_result
        if not text:
            text = await self.persona.render_message(
                'welcome', name=ctx.actor_name, bot_name=bot_name)
        if ctx.chat_type == 'private':
            help_text = await self.help_text(
                await self.role_for(ctx.actor_id), ctx.actor_id)
            if help_text:
                text += '\n\n' + help_text
        return CommandResult(True, text)

    async def _cmd_help(self, ctx: CommandContext, settings: dict) -> CommandResult:
        role = await self.role_for(ctx.actor_id, ctx.chat_id)
        text = await self.help_text(role, ctx.actor_id)
        if role == ROLE_USER:
            return CommandResult(True, text)
        cfg = self.cfg
        legacy = ['/retry - Regenerate the last answer',
                  '/undo - Remove the last exchange',
                  '/delete - Delete chat history',
                  '/statistics - Show usage statistics',
                  '/limit - Check your rate limit',
                  '/style - Choose a bot style',
                  '/model - Choose the AI model',
                  '/tools - Enable/disable AI tools']
        if cfg.memory is not None:
            legacy.append('/memory - View/clear what the bot remembers')
        if cfg.image_generation is not None:
            legacy.append('/imagine <prompt> - Generate an image')
        if cfg.files is not None:
            legacy.append('/listfiles - List your files')
            legacy.append('/deletefiles - Delete all your files')
        text += ('\n\nAI chat commands:\n' + '\n'.join(legacy) +
                 '\n\nYou can also send documents, images and voice messages.')
        return CommandResult(True, text)

    async def _cmd_pdf(self, ctx: CommandContext, settings: dict) -> CommandResult:
        return await self._send_configured_document(ctx)

    async def _cmd_document(self, ctx: CommandContext, settings: dict) -> CommandResult:
        return await self._send_configured_document(ctx)

    async def _send_configured_document(self, ctx: CommandContext) -> CommandResult:
        command = getattr(ctx, '_command_name', 'pdf')
        default_file = str((await self.get_settings(command)).get(
            'config', {}).get('default_file') or '')
        requested = (ctx.args[0] if ctx.args else default_file).strip()
        owner = str(ctx.actor_id)

        async def _asset_filename_by_tag(wanted: str) -> str | None:
            '''Learning-asset lookup by tag/filename (company files).'''
            if not wanted:
                return None
            wanted_low = wanted.casefold()
            assets = [d async for d in
                      self.db.collection('learning_assets').find({})
                      .sort('created_at', -1).limit(100)]
            asset = next(
                (a for a in assets
                 if wanted_low in str(a.get('tag') or '').casefold()
                 or str(a.get('tag') or '').casefold() in wanted_low
                 or wanted_low in str(a.get('filename') or '').casefold()),
                None)
            return str(asset['filename']) if asset and asset.get('filename') else None

        files = await self._document_list(str(ctx.actor_id))
        if not files:
            return CommandResult(
                False, 'No company file is saved yet. Learning > Company files '
                       'me tag ke saath file upload karo.')
        owner = 'common'
        filename = requested
        if filename:
            match = next((f for f in files if f.casefold() == filename.casefold()), None)
            if match is None:
                # Tag lookup: /pdf <topic> sends the tagged company asset.
                asset_name = await _asset_filename_by_tag(filename)
                if asset_name:
                    filename = asset_name
                else:
                    return CommandResult(
                        False, f'Document not found: {filename}\nAvailable: '
                               + ', '.join(files[:20]))
            else:
                filename = match
        else:
            filename = files[0]
        sent = await self._send_document(
            ctx, owner, filename,
            caption=await self._asset_caption(filename))
        if sent:
            return CommandResult(True, f'Sent {filename}.',
                                 data={'owner': owner, 'filename': filename})
        return CommandResult(
            True, f'Document available: {filename} (owner {owner}). '
                  'Open it from the dashboard or Telegram to download.',
            data={'owner': owner, 'filename': filename})

    async def _cmd_details(self, ctx: CommandContext, settings: dict) -> CommandResult:
        lines = []
        if ctx.chat_id and ctx.chat_type in ('group', 'supergroup'):
            record = await self.groups.get_group(ctx.chat_id) or {}
            business = record.get('business') or {}
            effective = await self.groups.effective_settings(ctx.chat_id)
            lines.append(f'Group: {business.get("name") or record.get("title") or ctx.chat_id}')
            if business.get('notes'):
                lines.append(f'Notes: {business["notes"]}')
            if effective.get('join_link'):
                lines.append(f'Join link: {effective["join_link"]}')
            lines.append(f'Reply mode: {effective.get("group_mode")}')
            lines.append(f'Links allowed: {effective.get("links_allowed")}')
        persona = await self.persona.get_persona()
        company = persona.get('company') or {}
        if company.get('notes'):
            lines.append(f'Notes: {company["notes"]}')
        if company.get('join_link'):
            lines.append(f'Join link: {company["join_link"]}')
        files = await self._document_list(str(ctx.actor_id))
        if files:
            lines.append('Documents: ' + ', '.join(files[:20]))
        if not lines:
            return CommandResult(False, 'No details are configured yet.')
        if ctx.args:
            sent = await self._send_configured_document(ctx)
            if sent.ok and sent.data:
                lines.append(sent.text)
        return CommandResult(True, '\n'.join(lines))

    async def _cmd_websearch(self, ctx: CommandContext, settings: dict) -> CommandResult:
        query = self._join(ctx.args) or ctx.text.strip()
        if not query:
            return CommandResult(False, 'Usage: /websearch <query>')
        services = self._services()
        web_search = services.web_search if services is not None else None
        if web_search is None:
            # keyless free web search even when no paid provider is configured
            from sirchatalot.config import WebSearchConfig
            from sirchatalot.tools.web import make_search_engine
            web_search = make_search_engine(WebSearchConfig(provider='duckduckgo'))
        results = await web_search.search(query)
        if not results:
            return CommandResult(True, f'No results for: {query}')
        lines = [f'Results for: {query}']
        for index, item in enumerate(results[:8], 1):
            title = item.get('title') or item.get('link') or 'Result'
            lines.append(f'{index}. {title}')
            if item.get('link'):
                lines.append(f'   {item["link"]}')
            if item.get('snippet'):
                lines.append(f'   {str(item["snippet"])[:220]}')
        return CommandResult(True, '\n'.join(lines), data={'results': results})

    async def _cmd_panel(self, ctx: CommandContext, settings: dict) -> CommandResult:
        services = self._services()
        groups = await self.groups.list_groups()
        files = await self.db.collection('files').count_documents({})
        users = await self.db.collection('users').count_documents({})
        lines = ['Admin panel',
                 f'Groups: {len(groups)}',
                 f'Users: {users}',
                 f'Documents: {files}',
                 'Commands: /grouppanel, /groupset, /learn, /owners, /fullmemory',
                 'Use the dashboard Command Center to run any command with a form.']
        if services is not None and services.chat is not None:
            lines.append(f'Default model: {self.cfg.default_model}')
        return CommandResult(True, '\n'.join(lines))

    async def _cmd_stop(self, ctx: CommandContext, settings: dict) -> CommandResult:
        await self.db.set_meta('bot_paused', '1')
        return CommandResult(True, 'Bot paused. Use /start to resume.')

    async def _cmd_learn(self, ctx: CommandContext, settings: dict) -> CommandResult:
        text = ctx.text.strip() or self._join(ctx.args)
        ok, message = await self.persona.lesson_action(text)
        return CommandResult(ok, message)

    async def _cmd_assigngroup(self, ctx: CommandContext, settings: dict) -> CommandResult:
        if not ctx.args:
            return CommandResult(False, 'Usage: /assigngroup <user_id> [group_id]')
        user_id = self._int(ctx.args[0])
        if user_id is None:
            return CommandResult(False, 'Operator id must be numeric.')
        group_id = self._group_arg(ctx, 1)
        if group_id is None:
            return CommandResult(False, 'Group id is required in private chat.')
        await self.groups.ensure_group(group_id)
        await self.groups.add_owner(group_id, user_id)
        await self.groups.add_global_owner(user_id, invited_by=ctx.actor_id)
        return CommandResult(True, f'Group {group_id} assigned to operator {user_id}.')

    async def _cmd_unassigngroup(self, ctx: CommandContext,
                                 settings: dict) -> CommandResult:
        group_id = self._group_arg(ctx, 0)
        if group_id is None:
            return CommandResult(False, 'Usage: /unassigngroup [group_id]')
        record = await self.groups.get_group(group_id)
        if not record:
            return CommandResult(False, f'Group {group_id} is not registered.')
        owners = list(record.get('owner_ids') or [])
        await self.db.save_group(group_id, {'owner_ids': []})
        for owner in owners:
            remaining = await self.groups.owner_group_ids(int(owner))
            if not remaining:
                await self.groups.remove_global_owner(int(owner))
        return CommandResult(True, f'Group {group_id} assignment removed.')

    async def _cmd_assign(self, ctx: CommandContext, settings: dict) -> CommandResult:
        if not ctx.args:
            return CommandResult(False, 'Usage: /assign <user_id|@username> [group_id]')
        target = ctx.args[0].strip()
        invitee_id = self._int(target) if target.lstrip('-').isdigit() else None
        invitee_username = target if target.startswith('@') else ''
        if invitee_id is None and not invitee_username:
            return CommandResult(False, 'Use a numeric Telegram id or @username.')
        group_id = self._group_arg(ctx, 1)
        token = secrets.token_urlsafe(24)
        expires = _now() + timedelta(days=INVITATION_TTL_DAYS)
        await self.db.add_invitation({
            'token_hash': _hash(token),
            'invitee_id': invitee_id,
            'invitee_username': invitee_username.lstrip('@'),
            'group_id': group_id,
            'invited_by': ctx.actor_id,
            'accepted': False,
            'expires_at': expires,
        })
        text = ('Group Owner invitation\n'
                f'Token: {token}\n'
                f'Group: {group_id or "any group they register"}\n'
                'The invitee replies /accept TOKEN in private chat. '
                f'Expires in {INVITATION_TTL_DAYS} days.')
        if ctx.bot is not None and ctx.chat_type in ('group', 'supergroup'):
            master = self.cfg.telegram.admin_id
            if master:
                try:
                    await ctx.bot.send_message(chat_id=master, text=text)
                    return CommandResult(True, 'Invitation token sent to your private chat.',
                                         data={'token': token, 'group_id': group_id})
                except Exception:
                    logger.warning('Could not DM invitation to master', exc_info=True)
        return CommandResult(True, text, data={'token': token, 'group_id': group_id})

    async def _cmd_accept(self, ctx: CommandContext, settings: dict) -> CommandResult:
        if not ctx.args:
            return CommandResult(False, 'Usage: /accept <token>')
        record = await self.db.find_invitation(_hash(ctx.args[0].strip()))
        if not record:
            return CommandResult(False, 'Invalid invitation token.')
        if record.get('accepted'):
            return CommandResult(False, 'This invitation was already used.')
        expires = record.get('expires_at')
        if isinstance(expires, datetime):
            if expires.tzinfo is None:
                expires = expires.replace(tzinfo=timezone.utc)
            if expires < _now():
                return CommandResult(False, 'This invitation has expired.')
        invitee_id = record.get('invitee_id')
        invitee_username = str(record.get('invitee_username') or '').lstrip('@')
        if invitee_id and int(invitee_id) != int(ctx.actor_id):
            return CommandResult(False, 'This invitation is for a different user.')
        if (not invitee_id and invitee_username
                and invitee_username.casefold() != ctx.username.lstrip('@').casefold()):
            return CommandResult(False, 'This invitation is for a different user.')
        await self.db.update_invitation(record['token_hash'], {
            'accepted': True, 'accepted_by': ctx.actor_id,
            'accepted_at': _now()})
        await self.groups.add_global_owner(ctx.actor_id,
                                          invited_by=record.get('invited_by'),
                                          username=ctx.username)
        group_id = record.get('group_id')
        if group_id is not None:
            await self.groups.add_owner(group_id, ctx.actor_id)
        extra = (f' Group {group_id} is now yours.' if group_id is not None
                 else ' Run /registergroup inside a group to attach one.')
        return CommandResult(True, 'You are now a Group Owner.' + extra)

    async def _cmd_verifygroup(self, ctx: CommandContext,
                               settings: dict) -> CommandResult:
        group_id = self._int(ctx.args[0]) if ctx.args else None
        if group_id is None:
            return CommandResult(False, 'Usage: /verifygroup <group_id>')
        ok = await self.groups.verify(group_id)
        return CommandResult(ok, f'Group {group_id} verified.' if ok
                             else f'Group {group_id} was not found.')

    async def _cmd_owners(self, ctx: CommandContext, settings: dict) -> CommandResult:
        owners = await self.groups.global_owners()
        groups = await self.groups.list_groups()
        pending = [i for i in await self.db.list_invitations()
                   if not i.get('accepted')]
        lines = [f'Master Owner: {self.cfg.telegram.admin_id or "not configured"}',
                 f'Group Owners: {len(owners)}']
        for uid, record in owners.items():
            lines.append(f'- {uid} ({record.get("username") or "no username"})')
        lines.append(f'Groups: {len(groups)}')
        for record in groups:
            lines.append(f'- {record.get("chat_id")}: '
                         f'{record.get("title") or "unnamed"} '
                         f'({record.get("status", "active")})')
        lines.append(f'Pending invitations: {len(pending)}')
        return CommandResult(True, '\n'.join(lines))

    async def _cmd_fullmemory(self, ctx: CommandContext,
                              settings: dict) -> CommandResult:
        target = self._int(ctx.args[0]) if ctx.args else ctx.reply_to_user_id
        if target is None:
            return CommandResult(False, 'Usage: /fullmemory <user_id> [on|off]')
        enabled = True
        if len(ctx.args) >= 2:
            flag = self._flag(ctx.args[1])
            if flag is None:
                return CommandResult(False, 'Use on or off.')
            enabled = flag
        if target <= 0:
            return CommandResult(False, 'A valid Telegram user id is required.')
        await self.db.set_full_memory(target, enabled, actor_id=ctx.actor_id)
        return CommandResult(
            True, f'Full memory {"ON" if enabled else "OFF"} for user {target}. '
                  'This never grants admin rights.')

    async def _cmd_memoryusers(self, ctx: CommandContext,
                               settings: dict) -> CommandResult:
        users = await self.db.list_full_memory_users()
        if not users:
            return CommandResult(True, 'No full-memory users are configured.')
        lines = [f'Full-memory users ({len(users)})']
        for item in users[:100]:
            lines.append(f'- {item.get("first_name") or item["user_id"]} '
                         f'({item["user_id"]}) since {item.get("since") or "-"}')
        return CommandResult(True, '\n'.join(lines), data={'users': users})

    async def _cmd_webtoken(self, ctx: CommandContext, settings: dict) -> CommandResult:
        if ctx.chat_type in ('group', 'supergroup'):
            return CommandResult(False, 'Run /webtoken in a private chat.')
        token = secrets.token_urlsafe(32)
        expires = _now() + timedelta(days=WEB_TOKEN_TTL_DAYS)
        await self.db.add_web_token({
            'token_hash': _hash(token), 'user_id': ctx.actor_id,
            'role': ctx.role, 'expires_at': expires,
        })
        return CommandResult(
            True, f'Dashboard token ({WEB_TOKEN_TTL_DAYS} days):\n{token}\n'
                  'Keep it private.', data={'token': token})

    async def _cmd_registergroup(self, ctx: CommandContext,
                                 settings: dict) -> CommandResult:
        if ctx.chat_type not in ('group', 'supergroup') or ctx.chat_id is None:
            return CommandResult(False, 'Run /registergroup inside a group.')
        if ctx.role not in (ROLE_GROUP_OWNER, ROLE_MASTER) and not ctx.is_group_admin:
            return CommandResult(
                False, 'Ask the master owner for an invitation first.')
        title = self._join(ctx.args) or ctx.actor_name
        record = await self.groups.register(
            ctx.chat_id, title=title, owner_id=ctx.actor_id,
            verified=bool(ctx.is_group_admin))
        status = record.get('status', 'pending')
        return CommandResult(
            True, f'Group {ctx.chat_id} registered ({status}). '
                  'You can only change this group\'s settings.')

    async def _cmd_mygroups(self, ctx: CommandContext, settings: dict) -> CommandResult:
        ids = await self.groups.visible_group_ids(
            ctx.actor_id, self.cfg.telegram.admin_id)
        if not ids:
            return CommandResult(True, 'You have no assigned groups.')
        lines = [f'Your groups ({len(ids)})']
        for group_id in ids:
            record = await self.groups.get_group(group_id) or {}
            business = record.get('business') or {}
            lines.append(f'- {group_id}: {business.get("name") or record.get("title") or "unnamed"} '
                         f'({record.get("status", "active")})')
        return CommandResult(True, '\n'.join(lines))

    async def _cmd_grouppanel(self, ctx: CommandContext,
                              settings: dict) -> CommandResult:
        ids = await self.groups.visible_group_ids(
            ctx.actor_id, self.cfg.telegram.admin_id)
        if not ids:
            return CommandResult(False, 'You have no assigned groups.')
        lines = [f'Assigned groups ({len(ids)})']
        for group_id in ids:
            effective = await self.groups.effective_settings(group_id)
            record = await self.groups.get_group(group_id) or {}
            lines.append(
                f'\nGroup {group_id} ({record.get("title") or "unnamed"})\n'
                f'Name: {effective.get("name") or "-"}\n'
                f'Join link: {effective.get("join_link") or "-"}\n'
                f'Reply mode: {effective.get("group_mode")}\n'
                f'bot_muted={effective.get("bot_muted")} '
                f'links_allowed={effective.get("links_allowed")} '
                f'link_removal={effective.get("link_removal")} '
                f'abuse_removal={effective.get("abuse_removal")} '
                f'fraud_removal={effective.get("fraud_removal")} '
                f'bot_removal={effective.get("bot_removal")}')
        return CommandResult(True, '\n'.join(lines))

    async def _cmd_groupset(self, ctx: CommandContext, settings: dict) -> CommandResult:
        if not ctx.args:
            return CommandResult(False, 'Usage: /groupset <key> <value> [group_id]')
        key = ctx.args[0].strip()
        if key not in DEFAULT_GROUP_SETTINGS:
            return CommandResult(
                False, 'Allowed keys: ' + ', '.join(DEFAULT_GROUP_SETTINGS))
        group_id = None
        value = ''
        if ctx.chat_type in ('group', 'supergroup') and ctx.chat_id is not None:
            group_id = str(ctx.chat_id)
            value = self._join(ctx.args, 1)
        else:
            if len(ctx.args) < 3:
                return CommandResult(
                    False, 'Usage: /groupset <key> <value> <group_id>')
            group_id = ctx.args[-1].strip()
            value = self._join(ctx.args[1:-1])
        record = await self.groups.get_group(group_id)
        if not record:
            return CommandResult(False, f'Group {group_id} is not registered.')
        if ctx.role != ROLE_MASTER and int(ctx.actor_id) not in {
                int(x) for x in (record.get('owner_ids') or [])}:
            return CommandResult(False, 'You cannot change this group.')
        if key in ('bot_muted', 'links_allowed', 'link_removal',
                   'abuse_removal', 'fraud_removal', 'bot_removal'):
            flag = self._flag(value)
            if flag is None:
                return CommandResult(False, f'{key} expects on or off.')
            value = flag
        elif key == 'group_mode':
            value = str(value).strip().casefold()
            if value not in ('all', 'mentions'):
                return CommandResult(False, 'group_mode expects all or mentions.')
        await self.groups.set_setting(group_id, key, value)
        return CommandResult(True, f'Group {group_id}: {key} updated.')


async def telegram_menu(db: Database, cfg) -> list[tuple[str, str]]:
    '''Enabled commands for set_my_commands (persisted enable/disable).'''
    center = CommandCenter(cfg, db, PersonaStore(db), GroupStore(db))
    return await center.menu()
