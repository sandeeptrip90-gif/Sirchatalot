'''
MCP (Model Context Protocol) client support.

Servers can be configured via the dashboard and stored in MongoDB.
At startup, enabled servers are connected, their tools are listed and registered
in the ToolRegistry under the name mcp__<server>__<tool>;
the whole server can be toggled per user with /tools (group key = server name).
'''

import asyncio
import ipaddress
import os
import socket
import urllib.parse
from contextlib import AsyncExitStack

from sirchatalot.config import McpServerConfig
from sirchatalot.db import Database
from sirchatalot.logging_setup import get_logger
from sirchatalot.tools import ToolRegistry, ToolResult

logger = get_logger('mcp')


def _openai_schema(server: str, tool) -> dict:
    return {
        'type': 'function',
        'function': {
            'name': f'mcp__{server}__{tool.name}',
            'description': (tool.description or tool.name)[:1024],
            'parameters': tool.inputSchema or {'type': 'object', 'properties': {}},
        },
    }


def _host_is_private(host: str) -> bool:
    '''Resolve host and check whether any address is non-public.'''
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return True
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global:
            return True
    return False


async def _validate_http_url(url: str, allow_private: bool = False) -> str | None:
    '''Validate an HTTP URL for SSRF protection. Returns error message or None if valid.'''
    try:
        parsed = urllib.parse.urlparse(url)
    except Exception:
        return 'Invalid URL format'
    if parsed.scheme not in ('http', 'https'):
        return 'Only http and https URLs are allowed'
    if not parsed.hostname:
        return 'URL must have a hostname'
    if not allow_private:
        try:
            if await asyncio.to_thread(_host_is_private, parsed.hostname):
                return 'Connections to private/internal addresses are not allowed'
        except Exception:
            return 'Could not validate URL hostname'
    return None


class MCPManager:
    def __init__(self, db: Database, registry: ToolRegistry):
        self.db = db
        self.registry = registry
        self._stack = AsyncExitStack()
        self._sessions: dict[str, object] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._server_configs: dict[str, McpServerConfig] = {}
        self._server_enabled: dict[str, bool] = {}
        self.connected: list[str] = []
        self._allow_private_ips = False  # Can be overridden for trusted local deployments

    def set_allow_private_ips(self, allow: bool) -> None:
        '''Allow connections to private IPs (for trusted local deployments only).'''
        self._allow_private_ips = allow

    async def load_from_database(self) -> None:
        '''Load all MCP server configurations from MongoDB.'''
        servers = await self.db.list_mcp_servers()
        for server_doc in servers:
            name = server_doc.get('name')
            if not name:
                continue
            enabled = server_doc.get('enabled', True)
            self._server_enabled[name] = enabled
            # Build McpServerConfig from stored document
            try:
                config = McpServerConfig(
                    name=name,
                    command=server_doc.get('command'),
                    args=server_doc.get('args', []),
                    env=server_doc.get('env', {}),
                    url=server_doc.get('url'),
                    headers=server_doc.get('headers', {}),
                    timeout_seconds=server_doc.get('timeout_seconds', 30.0),
                )
                self._server_configs[name] = config
            except Exception as e:
                logger.warning(f'Could not load MCP server "{name}": {e}')

    async def start(self) -> None:
        '''Connect all enabled servers from database; a failing server is skipped with a log.'''
        await self.load_from_database()
        for name, config in self._server_configs.items():
            if not self._server_enabled.get(name, True):
                logger.info(f'MCP server "{name}" is disabled, skipping')
                await self.db.update_mcp_server_status(name, 'disabled')
                continue
            try:
                await self._connect(config)
            except Exception as e:
                logger.error(f'Could not connect MCP server "{name}": {e}')
                await self.db.update_mcp_server_status(name, 'error', str(e))

    async def _connect(self, server: McpServerConfig) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        from mcp.client.streamable_http import streamablehttp_client

        # Validate HTTP URL if using streamable-http
        if server.url:
            error = await _validate_http_url(server.url, allow_private=self._allow_private_ips)
            if error:
                raise ValueError(f'Invalid MCP server URL: {error}')

        if server.command:
            # STDIO transport - validate command is allowed
            if not self._is_command_allowed(server.command):
                raise ValueError(f'Command "{server.command}" is not in the allowed list')
            transport = await self._stack.enter_async_context(stdio_client(
                StdioServerParameters(command=server.command, args=server.args,
                                      env=server.env or None)))
            read, write = transport
        else:
            # Streamable HTTP transport
            transport = await self._stack.enter_async_context(
                streamablehttp_client(server.url, headers=server.headers or None))
            read, write = transport[0], transport[1]

        session = await self._stack.enter_async_context(ClientSession(read, write))
        async with asyncio.timeout(server.timeout_seconds):
            await session.initialize()
            tools = (await session.list_tools()).tools
        self._sessions[server.name] = session
        self._locks[server.name] = asyncio.Lock()
        for tool in tools:
            self.registry.register_mcp_tool(
                server.name, _openai_schema(server.name, tool),
                self._make_handler(server, tool.name))
        self.connected.append(server.name)
        tool_list = [t.name for t in tools]
        await self.db.update_mcp_server_status(server.name, 'connected', tool_count=len(tools), tools=tool_list)
        logger.info(f'MCP server "{server.name}" connected with '
                    f'{len(tools)} tools: {tool_list}')

    def _is_command_allowed(self, command: str) -> bool:
        '''Check if a command is in the allowed list from environment.'''
        allowed = os.environ.get('MCP_ALLOWED_COMMANDS', '')
        if not allowed:
            # If no allowlist configured, allow all (backward compatibility)
            return True
        allowed_commands = {c.strip() for c in allowed.split(',')}
        return command in allowed_commands

    def _make_handler(self, server: McpServerConfig, tool_name: str):
        async def handler(ctx, args: dict) -> ToolResult:
            session = self._sessions.get(server.name)
            if session is None:
                return ToolResult(for_model=f'MCP server {server.name} is not connected')
            # MCP sessions are not safe for concurrent requests over one pipe
            async with self._locks[server.name]:
                async with asyncio.timeout(server.timeout_seconds):
                    result = await session.call_tool(tool_name, args or {})
            texts = [c.text for c in result.content if getattr(c, 'text', None)]
            text = '\n'.join(texts) or '(no text content)'
            if getattr(result, 'isError', False):
                return ToolResult(for_model=f'Tool error: {text}')
            return ToolResult(for_model=text[:20000])
        return handler

    # ---- Dynamic server management ----

    async def add_server(self, config: McpServerConfig, enabled: bool = True) -> dict:
        '''Add a new MCP server and optionally connect it.'''
        if config.name in self._server_configs:
            raise ValueError(f'Server "{config.name}" already exists')
        self._server_configs[config.name] = config
        self._server_enabled[config.name] = enabled
        # Persist to database
        server_doc = {
            'name': config.name,
            'command': config.command,
            'args': config.args,
            'env': config.env,
            'url': config.url,
            'headers': config.headers,
            'timeout_seconds': config.timeout_seconds,
            'enabled': enabled,
        }
        await self.db.save_mcp_server(server_doc)
        if enabled:
            try:
                await self._connect(config)
                return {'status': 'connected', 'tools': [t.name for t in (await self._get_tools(config))]}
            except Exception as e:
                logger.error(f'Could not connect MCP server "{config.name}": {e}')
                await self.db.update_mcp_server_status(config.name, 'error', str(e))
                return {'status': 'error', 'error': str(e)}
        return {'status': 'disabled'}

    async def _get_tools(self, config: McpServerConfig):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        from mcp.client.streamable_http import streamablehttp_client

        if config.command:
            transport = await self._stack.enter_async_context(stdio_client(
                StdioServerParameters(command=config.command, args=config.args,
                                      env=config.env or None)))
            read, write = transport
        else:
            transport = await self._stack.enter_async_context(
                streamablehttp_client(config.url, headers=config.headers or None))
            read, write = transport[0], transport[1]
        session = await self._stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        return (await session.list_tools()).tools

    async def remove_server(self, name: str) -> bool:
        '''Remove an MCP server completely.'''
        if name not in self._server_configs:
            return False
        await self.disconnect_server(name)
        del self._server_configs[name]
        self._server_enabled.pop(name, None)
        return await self.db.delete_mcp_server(name)

    async def update_server(self, config: McpServerConfig, enabled: bool | None = None) -> dict:
        '''Update an existing MCP server configuration.'''
        if config.name not in self._server_configs:
            raise ValueError(f'Server "{config.name}" does not exist')
        was_connected = config.name in self._sessions
        was_enabled = self._server_enabled.get(config.name, True)
        new_enabled = enabled if enabled is not None else was_enabled

        # If connected, disconnect first
        if was_connected:
            await self.disconnect_server(config.name)

        # Update config
        self._server_configs[config.name] = config
        self._server_enabled[config.name] = new_enabled

        # Persist to database
        server_doc = {
            'name': config.name,
            'command': config.command,
            'args': config.args,
            'env': config.env,
            'url': config.url,
            'headers': config.headers,
            'timeout_seconds': config.timeout_seconds,
            'enabled': new_enabled,
        }
        await self.db.save_mcp_server(server_doc)

        # Reconnect if enabled
        if new_enabled:
            try:
                await self._connect(config)
                return {'status': 'connected', 'tools': [t.name for t in (await self._get_tools(config))]}
            except Exception as e:
                logger.error(f'Could not reconnect MCP server "{config.name}": {e}')
                await self.db.update_mcp_server_status(config.name, 'error', str(e))
                return {'status': 'error', 'error': str(e)}
        return {'status': 'disabled'}

    async def connect_server(self, name: str) -> dict:
        '''Connect a disabled/enabled but disconnected server.'''
        config = self._server_configs.get(name)
        if not config:
            raise ValueError(f'Server "{name}" not found')
        if name in self._sessions:
            return {'status': 'already_connected'}
        self._server_enabled[name] = True
        await self.db.save_mcp_server({'name': name, 'enabled': True})
        try:
            await self._connect(config)
            return {'status': 'connected', 'tools': [t.name for t in (await self._get_tools(config))]}
        except Exception as e:
            logger.error(f'Could not connect MCP server "{name}": {e}')
            await self.db.update_mcp_server_status(name, 'error', str(e))
            return {'status': 'error', 'error': str(e)}

    async def disconnect_server(self, name: str) -> bool:
        '''Disconnect a server and unregister its tools.'''
        if name not in self._sessions:
            return False
        # Unregister tools
        self.registry.unregister_group(name)
        # Close session
        session = self._sessions.pop(name)
        try:
            await session.__aexit__(None, None, None)
        except Exception:
            pass
        self._locks.pop(name, None)
        if name in self.connected:
            self.connected.remove(name)
        self._server_enabled[name] = False
        await self.db.update_mcp_server_status(name, 'disconnected')
        await self.db.save_mcp_server({'name': name, 'enabled': False})
        logger.info(f'MCP server "{name}" disconnected')
        return True

    async def test_connection(self, config: McpServerConfig) -> dict:
        '''Test connection to an MCP server without persisting.'''
        # Validate HTTP URL if using streamable-http
        if config.url:
            error = await _validate_http_url(config.url, allow_private=self._allow_private_ips)
            if error:
                return {'ok': False, 'error': error}
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
            from mcp.client.streamable_http import streamablehttp_client

            if config.command:
                transport = await asyncio.to_thread(stdio_client,
                    StdioServerParameters(command=config.command, args=config.args,
                                          env=config.env or None))
                read, write = transport
            else:
                transport = await asyncio.to_thread(
                    streamablehttp_client, config.url, headers=config.headers or None)
                read, write = transport[0], transport[1]
            session = ClientSession(read, write)
            await asyncio.wait_for(session.initialize(), timeout=config.timeout_seconds)
            tools = (await session.list_tools()).tools
            await session.__aexit__(None, None, None)
            return {'ok': True, 'tools': [t.name for t in tools]}
        except Exception as e:
            return {'ok': False, 'error': str(e)}

    async def refresh_tools(self, name: str) -> dict:
        '''Refresh tools for a connected server.'''
        if name not in self._sessions:
            return {'ok': False, 'error': 'Server not connected'}
        config = self._server_configs.get(name)
        if not config:
            return {'ok': False, 'error': 'Server config not found'}
        try:
            # Unregister old tools
            self.registry.unregister_group(name)
            # Reconnect to get fresh tools
            session = self._sessions[name]
            await session.__aexit__(None, None, None)
            await self._connect(config)
            return {'ok': True, 'tools': [t.name for t in (await self._get_tools(config))]}
        except Exception as e:
            logger.error(f'Could not refresh tools for MCP server "{name}": {e}')
            return {'ok': False, 'error': str(e)}

    async def get_server_status(self, name: str) -> dict | None:
        '''Get the status of an MCP server.'''
        config = self._server_configs.get(name)
        if not config:
            return None
        return {
            'name': name,
            'enabled': self._server_enabled.get(name, True),
            'connected': name in self._sessions,
            'transport': 'stdio' if config.command else 'http',
            'config': {
                'command': config.command,
                'args': config.args,
                'url': config.url,
                'timeout_seconds': config.timeout_seconds,
            },
            'tools': [t.name for t in (await self._get_tools(config))] if name in self._sessions else [],
        }

    async def stop(self) -> None:
        for name in self.connected:
            self.registry.unregister_group(name)
        self._sessions.clear()
        try:
            await self._stack.aclose()
        except Exception as e:
            logger.warning(f'Error closing MCP connections: {e}')