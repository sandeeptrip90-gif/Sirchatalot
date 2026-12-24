'''
Generic S3-compatible media storage (Filebase, AWS S3, MinIO, Cloudflare R2).

Everything needed to connect is supplied at runtime from the dashboard
(endpoint, access key id, secret access key, region, bucket), so this module
stores no provider-specific values. Requests are signed with AWS Signature
Version 4 using only the standard library + aiohttp (already a dependency) —
no boto3 required. Secrets are never returned by the dashboard API.
'''

from __future__ import annotations

import hashlib
import hmac
import re
from datetime import datetime, timezone
from urllib.parse import quote, urlsplit
from xml.etree import ElementTree

import aiohttp

from sirchatalot.db import _decrypt_value, _encrypt_value
from sirchatalot.logging_setup import get_logger

logger = get_logger('storage')

DEFAULT_ENDPOINT = 'https://s3.filebase.com'
DEFAULT_REGION = 'auto'
DEFAULT_BUCKET = 'sirchatalot-media'
SETTINGS_KEY = 'media_storage'


class StorageError(Exception):
    '''Any media-storage failure (never carries credentials in its message).'''


def _hmac(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode('utf-8'), hashlib.sha256).digest()


def _signing_key(secret: str, date_stamp: str, region: str) -> bytes:
    k_date = _hmac(('AWS4' + secret).encode('utf-8'), date_stamp)
    k_region = _hmac(k_date, region)
    k_service = _hmac(k_region, 's3')
    return _hmac(k_service, 'aws4_request')


def _xml_names(tag: str) -> list:
    return re.findall(r'<Name>([^<]+)</Name>', tag)


class S3Storage:
    '''Minimal SigV4-signed S3 client for one endpoint/bucket configuration.'''

    def __init__(self, endpoint: str, access_key_id: str,
                 secret_access_key: str, region: str = DEFAULT_REGION,
                 bucket: str = '', prefix: str = ''):
        endpoint = str(endpoint or '').strip().rstrip('/')
        parsed = urlsplit(endpoint)
        if parsed.scheme not in ('http', 'https') or not parsed.netloc:
            raise StorageError('A valid endpoint URL is required')
        self.endpoint = endpoint
        self.host = parsed.netloc
        self.access_key_id = str(access_key_id or '').strip()
        self.secret_access_key = str(secret_access_key or '').strip()
        self.region = str(region or DEFAULT_REGION).strip() or DEFAULT_REGION
        self.bucket = str(bucket or '').strip()
        self.prefix = str(prefix or '').strip().strip('/')

    @property
    def configured(self) -> bool:
        return bool(self.access_key_id and self.secret_access_key)

    def for_bucket(self, bucket: str) -> 'S3Storage':
        '''Same endpoint/credentials, addressed to another bucket, no prefix.'''
        return S3Storage(self.endpoint, self.access_key_id,
                         self.secret_access_key, self.region,
                         bucket=bucket, prefix='')

    async def head_object(self, key: str) -> bool:
        try:
            await self._request('HEAD', self._bucket_path(key))
            return True
        except StorageError as exc:
            if 'HTTP 404' in str(exc):
                return False
            raise

    def _full_key(self, key: str) -> str:
        key = str(key).strip().lstrip('/')
        return f'{self.prefix}/{key}' if self.prefix and key else key

    def _bucket_path(self, key: str = '') -> str:
        quoted = quote(self._full_key(key), safe='/')
        return f'/{self.bucket}/{quoted}' if quoted else f'/{self.bucket}'

    def _headers(self, method: str, path: str, query: str, payload: bytes,
                 content_type: str | None, now: datetime | None = None) -> dict:
        now = now or datetime.now(timezone.utc)
        amz_date = now.strftime('%Y%m%dT%H%M%SZ')
        date_stamp = now.strftime('%Y%m%d')
        payload_hash = hashlib.sha256(payload or b'').hexdigest()
        headers = {
            'host': self.host,
            'x-amz-content-sha256': payload_hash,
            'x-amz-date': amz_date,
        }
        if content_type:
            headers['content-type'] = content_type
        signed = ';'.join(sorted(headers))
        canonical_headers = ''.join(f'{k}:{headers[k]}\n' for k in sorted(headers))
        canonical = '\n'.join([method, path, query, canonical_headers,
                               signed, payload_hash])
        scope = f'{date_stamp}/{self.region}/s3/aws4_request'
        to_sign = '\n'.join(['AWS4-HMAC-SHA256', amz_date, scope,
                             hashlib.sha256(canonical.encode('utf-8')).hexdigest()])
        signature = hmac.new(
            _signing_key(self.secret_access_key, date_stamp, self.region),
            to_sign.encode('utf-8'), hashlib.sha256).hexdigest()
        headers['Authorization'] = (
            f'AWS4-HMAC-SHA256 Credential={self.access_key_id}/{scope}, '
            f'SignedHeaders={signed}, Signature={signature}')
        return headers

    async def _request(self, method: str, path: str, query: str = '',
                       data: bytes | None = None,
                       content_type: str | None = None) -> tuple:
        if not self.configured:
            raise StorageError('Media storage is not configured')
        payload = data or b''
        headers = self._headers(method, path, query, payload, content_type)
        url = self.endpoint + path + (f'?{query}' if query else '')
        timeout = aiohttp.ClientTimeout(total=60)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.request(
                        method, url, data=payload or None,
                        headers=headers) as response:
                    body = await response.read()
                    status = response.status
        except StorageError:
            raise
        except Exception as exc:
            raise StorageError(
                f'Could not reach the storage endpoint ({type(exc).__name__})') from exc
        if status >= 300:
            snippet = body.decode('utf-8', 'replace')[:300]
            raise StorageError(f'S3 {method} failed (HTTP {status}): {snippet}')
        return status, body

    async def list_buckets(self) -> list:
        _status, body = await self._request('GET', '/')
        try:
            root = ElementTree.fromstring(body)
        except ElementTree.ParseError as exc:
            raise StorageError('Storage endpoint returned an unreadable response') from exc
        names = []
        for elem in root.iter():
            if elem.tag.rsplit('}', 1)[-1] == 'Name' and elem.text:
                names.append(elem.text.strip())
        return names

    async def head_bucket(self) -> bool:
        if not self.bucket:
            raise StorageError('A bucket name is required')
        try:
            await self._request('HEAD', self._bucket_path())
            return True
        except StorageError as exc:
            if 'HTTP 404' in str(exc):
                return False
            raise

    async def create_bucket(self) -> None:
        if not self.bucket:
            raise StorageError('A bucket name is required')
        if self.region in ('auto', 'us-east-1', ''):
            await self._request('PUT', self._bucket_path())
        else:
            body = (f'<?xml version="1.0" encoding="UTF-8"?>'
                    f'<CreateBucketConfiguration '
                    f'xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
                    f'<LocationConstraint>{self.region}</LocationConstraint>'
                    f'</CreateBucketConfiguration>').encode()
            await self._request('PUT', self._bucket_path(), data=body,
                                content_type='application/xml')

    async def put_object(self, key: str, data: bytes,
                         content_type: str = 'application/octet-stream') -> str:
        if not self.bucket:
            raise StorageError('A bucket name is required')
        await self._request('PUT', self._bucket_path(key), data=data,
                            content_type=content_type)
        return self._full_key(key)

    async def get_object(self, key: str) -> bytes:
        _status, body = await self._request('GET', self._bucket_path(key))
        return body

    async def delete_object(self, key: str) -> None:
        await self._request('DELETE', self._bucket_path(key))

    async def test_connection(self) -> dict:
        '''Verify credentials, bucket access, and a put/get/delete round-trip.'''
        buckets = await self.list_buckets()
        created_bucket = False
        if self.bucket:
            if not await self.head_bucket():
                await self.create_bucket()
                created_bucket = True
                await self.head_bucket()
            test_key = '.sirchatalot-storage-test'
            await self.put_object(test_key, b'ok', 'text/plain')
            try:
                roundtrip = await self.get_object(test_key)
                if roundtrip != b'ok':
                    raise StorageError('Storage round-trip returned unexpected data')
            finally:
                await self.delete_object(test_key)
        return {
            'ok': True,
            'buckets': buckets,
            'bucket': self.bucket or None,
            'bucket_exists': bool(self.bucket),
            'created_bucket': created_bucket,
            'object_test': bool(self.bucket),
        }


# ---- dashboard settings (persisted in Mongo overrides, secret encrypted) ----

def public_settings(stored: dict | None) -> dict:
    '''Masked settings for the dashboard API — the secret is never returned.'''
    stored = stored or {}
    secret = stored.get('secret_access_key') or ''
    plain_secret = _decrypt_value(secret) if secret else ''
    unreadable = bool(secret) and secret.startswith('gAAAAA') \
        and plain_secret == secret
    return {
        'configured': bool(stored.get('access_key_id') and secret),
        # The saved secret cannot be decrypted (encryption key rotated):
        # every storage call will fail until the operator re-enters it.
        # Never present the ciphertext tail as if it were the secret tail.
        'secret_unreadable': unreadable,
        'endpoint': stored.get('endpoint') or DEFAULT_ENDPOINT,
        'region': stored.get('region') or DEFAULT_REGION,
        'bucket': stored.get('bucket') or '',
        'prefix': stored.get('prefix') or '',
        'access_key_id': stored.get('access_key_id') or '',
        'secret_access_key_set': bool(secret),
        'secret_access_key_masked': (
            '' if unreadable else ('••••••••' + plain_secret[-4:]) if plain_secret else ''),
    }


def decrypt_settings(stored: dict | None) -> dict:
    '''Internal settings with the secret decrypted for client construction.'''
    stored = stored or {}
    return {
        'endpoint': stored.get('endpoint') or DEFAULT_ENDPOINT,
        'region': stored.get('region') or DEFAULT_REGION,
        'bucket': stored.get('bucket') or '',
        'prefix': stored.get('prefix') or '',
        'access_key_id': stored.get('access_key_id') or '',
        'secret_access_key': _decrypt_value(stored.get('secret_access_key') or ''),
    }


def merge_settings(stored: dict | None, body: dict) -> dict:
    '''Merge a dashboard form submission; blank secret keeps the saved one.'''
    stored = dict(stored or {})
    endpoint = str(body.get('endpoint') or stored.get('endpoint')
                   or DEFAULT_ENDPOINT).strip()
    region = str(body.get('region') or stored.get('region')
                 or DEFAULT_REGION).strip() or DEFAULT_REGION
    bucket = str(body.get('bucket') if body.get('bucket') is not None
                 else stored.get('bucket') or '').strip()
    prefix = str(body.get('prefix') if body.get('prefix') is not None
                 else stored.get('prefix') or '').strip()
    access_key_id = str(body.get('access_key_id')
                        if body.get('access_key_id') is not None
                        else stored.get('access_key_id') or '').strip()
    secret = str(body.get('secret_access_key') or '').strip()
    merged = {
        'endpoint': endpoint,
        'region': region,
        'bucket': bucket,
        'prefix': prefix,
        'access_key_id': access_key_id,
        'secret_access_key': (_encrypt_value(secret) if secret
                              else stored.get('secret_access_key') or ''),
    }
    return merged


async def load_client(db) -> S3Storage | None:
    '''The configured media-storage client, or None when not configured.

    Reads the dashboard overrides (meta ``dashboard_overrides``) exactly like
    startup does, so saving settings in the UI takes effect immediately.
    '''
    import json

    try:
        raw = await db.get_meta('dashboard_overrides')
        data = json.loads(raw) if raw else {}
    except Exception:
        logger.warning('Could not load media storage settings', exc_info=True)
        return None
    stored = data.get('media_storage') if isinstance(data, dict) else None
    if not isinstance(stored, dict):
        return None
    client = client_from_settings(decrypt_settings(stored))
    return client if client.configured and client.bucket else None


def client_from_settings(settings: dict) -> S3Storage:
    return S3Storage(
        endpoint=settings.get('endpoint') or DEFAULT_ENDPOINT,
        access_key_id=settings.get('access_key_id') or '',
        secret_access_key=settings.get('secret_access_key') or '',
        region=settings.get('region') or DEFAULT_REGION,
        bucket=settings.get('bucket') or '',
        prefix=settings.get('prefix') or '',
    )
