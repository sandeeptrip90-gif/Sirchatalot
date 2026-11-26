'''
Liveness heartbeat shared by the bot and the container healthcheck, plus an
optional HTTP health endpoint for platform health checks (Render, Fly, K8s).

The heartbeat file is best-effort only: permanent state lives in MongoDB.
'''

import json
import os
import time

from sirchatalot.logging_setup import get_logger

logger = get_logger('health')

HEARTBEAT_PATH = './data/heartbeat'
DEFAULT_HEALTH_PATH = '/health'


def write_heartbeat(path: str, *, ok: bool, last_ok: float,
                    now: float | None = None) -> None:
    '''Atomically record the latest tick. Never raises: a failed heartbeat write
    must not take the bot down (the healthcheck notices the stale file anyway).'''
    payload = {'ts': now if now is not None else time.time(),
               'last_ok': last_ok, 'ok': ok}
    tmp = f'{path}.tmp'
    try:
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(payload, f)
        os.replace(tmp, path)
    except OSError:
        pass


def check_heartbeat(path: str, max_age: float,
                    now: float | None = None) -> tuple[int, str]:
    '''Return (exit code, message) for the container healthcheck.'''
    try:
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        ts = float(data['ts'])
        last_ok = float(data['last_ok'])
    except (OSError, ValueError, KeyError, TypeError) as e:
        return 1, f'no usable heartbeat at {path}: {type(e).__name__}: {e}'

    now = now if now is not None else time.time()
    age = now - ts
    if age > max_age:
        return 1, f'heartbeat is stale: {age:.0f}s old (limit {max_age:.0f}s)'
    down_for = now - last_ok
    if down_for > max_age:
        return 1, f'Telegram API unreachable for {down_for:.0f}s (limit {max_age:.0f}s)'
    return 0, f'ok: heartbeat {age:.0f}s old, API reachable {down_for:.0f}s ago'


class HealthServer:
    '''
    Tiny aiohttp endpoint used by hosting platforms. It answers 200 only when
    MongoDB answers ping; failures return a generic 503 with no driver details.
    Set SIRCHATALOT_HEALTH_PORT (or Render's PORT) to enable it.
    '''

    def __init__(self, db, path: str | None = None):
        self.db = db
        self.path = path or os.environ.get('SIRCHATALOT_HEALTH_PATH', DEFAULT_HEALTH_PATH)
        self._runner = None
        self._site = None

    async def _handle(self, request):
        from aiohttp import web
        ok = await self.db.ping()
        status = 200 if ok else 503
        return web.json_response({'status': 'ok' if ok else 'unavailable'},
                                 status=status)

    async def start(self) -> None:
        raw_port = (os.environ.get('SIRCHATALOT_HEALTH_PORT')
                    or os.environ.get('PORT'))
        if not raw_port:
            return
        try:
            port = int(raw_port)
        except ValueError:
            logger.warning('Invalid SIRCHATALOT_HEALTH_PORT, health endpoint disabled')
            return
        from aiohttp import web
        app = web.Application()
        app.router.add_get(self.path, self._handle)
        self._runner = web.AppRunner(app, access_log=None)
        try:
            await self._runner.setup()
            self._site = web.TCPSite(
                self._runner,
                os.environ.get('SIRCHATALOT_HEALTH_HOST', '0.0.0.0'), port)
            await self._site.start()
            logger.info('Health endpoint listening on port %s%s', port, self.path)
        except OSError:
            # never prevent the bot from starting because a port is taken
            logger.warning('Could not start health endpoint on port %s', port)
            await self.stop()

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
        self._runner = None
        self._site = None
