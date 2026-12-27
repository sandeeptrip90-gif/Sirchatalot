'''
Minimal in-memory stand-in for the subset of the PyMongo Async API used by
SirChatalot. Unit tests run the real Database/FilesRAG code against it; the
optional integration test uses a real Atlas cluster instead.
'''

import copy
import time

from bson import ObjectId
from pymongo.errors import OperationFailure


def _get_path(doc: dict, key: str):
    value = doc
    for part in key.split('.'):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _pop_path(doc: dict, key: str) -> None:
    """Remove a (possibly dotted) key, mirroring Mongo exclusion projections."""
    parts = key.split('.')
    target = doc
    for part in parts[:-1]:
        if not isinstance(target, dict) or part not in target:
            return
        target = target[part]
    if isinstance(target, dict):
        target.pop(parts[-1], None)


def matches(doc: dict, query: dict) -> bool:
    for key, expected in query.items():
        if key == '$and':
            if not all(matches(doc, sub) for sub in expected):
                return False
            continue
        actual = _get_path(doc, key)
        if isinstance(expected, dict) and any(
                k.startswith('$') for k in expected):
            for op, value in expected.items():
                if op == '$in' and actual not in value:
                    return False
                if op == '$nin' and actual in value:
                    return False
                if op == '$lte' and not (actual is not None and actual <= value):
                    return False
                if op == '$gte' and not (actual is not None and actual >= value):
                    return False
                if op == '$gt' and not (actual is not None and actual > value):
                    return False
                if op == '$lt' and not (actual is not None and actual < value):
                    return False
                if op == '$ne' and actual == value:
                    return False
                if op == '$eq' and actual != value:
                    return False
        elif actual != expected:
            return False
    return True


class AttrDict(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class FakeResult:
    def __init__(self, *, inserted_id=None, inserted_ids=None,
                 deleted_count=0, matched_count=0, modified_count=0,
                 upserted_id=None):
        self.inserted_id = inserted_id
        self.inserted_ids = inserted_ids or []
        self.deleted_count = deleted_count
        self.matched_count = matched_count
        self.modified_count = modified_count
        self.upserted_id = upserted_id


class FakeCursor:
    def __init__(self, docs, projection=None):
        self._docs = [copy.deepcopy(d) for d in docs]
        self._projection = projection
        self._sort = None
        self._skip = 0
        self._limit = None

    def sort(self, keys, direction=1):
        self._sort = keys if isinstance(keys, (list, tuple)) else [(keys, direction)]
        return self

    def skip(self, count):
        self._skip = count
        return self

    def limit(self, count):
        self._limit = count
        return self

    def _prepare(self):
        docs = self._docs
        if self._sort:
            for key, direction in reversed(self._sort):
                docs.sort(key=lambda d: (d.get(key) is None, d.get(key)),
                          reverse=direction == -1)
        docs = docs[self._skip:]
        if self._limit is not None:
            docs = docs[:self._limit]
        if self._projection:
            include = {k for k, v in self._projection.items() if v}
            exclude = {k for k, v in self._projection.items() if not v}
            prepared = []
            for doc in docs:
                if include:
                    doc = {k: v for k, v in doc.items() if k in include}
                for k in exclude:
                    _pop_path(doc, k)
                prepared.append(doc)
            docs = prepared
        return docs

    def __aiter__(self):
        async def iterate():
            for doc in self._prepare():
                yield AttrDict(doc)
        return iterate()


class FakeCollection:
    def __init__(self, name, database):
        self.name = name
        self.database = database
        self.docs: list[dict] = database.docs.setdefault(name, [])
        self.indexes = []
        self.vector_search_supported = True

    async def create_index(self, keys, unique=False):
        self.indexes.append((keys, unique))
        return f'{self.name}_{len(self.indexes)}'

    async def find_one(self, query=None, projection=None, sort=None):
        docs = [d for d in self.docs if matches(d, query or {})]
        if sort:
            for key, direction in reversed(sort):
                docs.sort(key=lambda d: (d.get(key) is None, d.get(key)),
                          reverse=direction == -1)
        if not docs:
            return None
        doc = copy.deepcopy(docs[0])
        if projection:
            include = {k for k, v in projection.items() if v}
            exclude = {k for k, v in projection.items() if not v}
            if include:
                doc = {k: v for k, v in doc.items() if k in include}
            for k in exclude:
                _pop_path(doc, k)
        return AttrDict(doc)

    def find(self, query=None, projection=None):
        return FakeCursor(
            [d for d in self.docs if matches(d, query or {})], projection)

    async def count_documents(self, query=None):
        return sum(1 for d in self.docs if matches(d, query or {}))

    async def distinct(self, field):
        return list({d.get(field) for d in self.docs if field in d})

    async def insert_one(self, doc):
        doc = copy.deepcopy(doc)
        doc.setdefault('_id', ObjectId())
        self.docs.append(doc)
        return FakeResult(inserted_id=doc['_id'])

    async def insert_many(self, docs):
        inserted = []
        for doc in docs:
            inserted.append((await self.insert_one(doc)).inserted_id)
        return FakeResult(inserted_ids=inserted)

    async def update_one(self, query, update, upsert=False):
        for doc in self.docs:
            if matches(doc, query):
                self._apply_update(doc, update)
                return FakeResult(matched_count=1, modified_count=1)
        if upsert:
            doc = copy.deepcopy(query)
            doc.setdefault('_id', ObjectId())
            self._apply_insert(doc, update)
            self.docs.append(doc)
            return FakeResult(matched_count=0, upserted_id=doc['_id'])
        return FakeResult()

    def _apply_insert(self, doc, update):
        for key, value in update.get('$set', {}).items():
            self._set_path(doc, key, value)
        for key, value in update.get('$setOnInsert', {}).items():
            self._set_path(doc, key, value)
        for key, value in update.get('$inc', {}).items():
            doc[key] = doc.get(key, 0) + value

    def _apply_update(self, doc, update):
        for key, value in update.get('$set', {}).items():
            self._set_path(doc, key, value)
        for key, value in update.get('$inc', {}).items():
            doc[key] = doc.get(key, 0) + value

    @staticmethod
    def _set_path(doc, key, value):
        # Mongo dotted paths nest arbitrarily deep (value.media.file_id);
        # walk/create every level instead of only splitting once.
        parts = key.split('.')
        target = doc
        for part in parts[:-1]:
            nxt = target.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                target[part] = nxt
            target = nxt
        target[parts[-1]] = value

    async def delete_one(self, query):
        for index, doc in enumerate(self.docs):
            if matches(doc, query):
                self.docs.pop(index)
                return FakeResult(deleted_count=1)
        return FakeResult()

    async def delete_many(self, query):
        before = len(self.docs)
        self.docs[:] = [d for d in self.docs if not matches(d, query)]
        return FakeResult(deleted_count=before - len(self.docs))

    async def aggregate(self, pipeline):
        stage = pipeline[0]
        if '$vectorSearch' not in stage:
            raise OperationFailure('unknown stage', code=40324)
        if not self.vector_search_supported:
            raise OperationFailure('Unrecognized pipeline stage name: '
                                   '$vectorSearch', code=40324)
        config = stage['$vectorSearch']
        owners = config.get('filter', {}).get('owner', {}).get('$in', [])
        from sirchatalot.files.rag import cosine_distance
        candidates = []
        for doc in self.docs:
            if owners and doc.get('owner') not in owners:
                continue
            score = 1 - cosine_distance(config['queryVector'],
                                        doc.get('embedding', []))
            item = AttrDict(copy.deepcopy(doc))
            item['score'] = score
            candidates.append(item)
        candidates.sort(key=lambda d: d['score'], reverse=True)
        return FakeCursor(candidates[:config.get('limit', 10)])


class FakeGridFSBucket:
    def __init__(self, database, bucket_name='fs'):
        self.files = database.gridfs.setdefault(bucket_name, [])

    async def upload_from_stream(self, filename, source, metadata=None, **kwargs):
        file_id = ObjectId()
        data = source.read() if hasattr(source, 'read') else bytes(source)
        self.files.append(AttrDict({
            '_id': file_id, 'filename': filename, 'length': len(data),
            'uploadDate': time.time(),
            'metadata': copy.deepcopy(metadata or {}),
            '_data': bytes(data),
        }))
        return file_id

    def find(self, query=None):
        docs = []
        for doc in self.files:
            flat = dict(doc)
            flat.update(doc.get('metadata', {}))
            if matches(flat, query or {}):
                docs.append(doc)
        return FakeCursor(docs)

    async def open_download_stream(self, file_id):
        for doc in self.files:
            if doc['_id'] == file_id:
                data = doc['_data']
                class Stream:
                    async def read(self):
                        return data
                return Stream()
        raise KeyError(file_id)

    async def delete(self, file_id):
        before = len(self.files)
        self.files[:] = [f for f in self.files if f['_id'] != file_id]
        if len(self.files) == before:
            raise KeyError(file_id)


class FakeAsyncDatabase:
    def __init__(self, name, client):
        self.name = name
        self.client = client
        self.docs = client.docs.setdefault(name, {})
        self.gridfs = client.gridfs.setdefault(name, {})
        self.collections = {}

    def __getitem__(self, name):
        if name not in self.collections:
            self.collections[name] = FakeCollection(name, self)
        return self.collections[name]

    async def command(self, *args, **kwargs):
        return {'ok': 1}


class FakeAdmin:
    def __init__(self, client):
        self.client = client

    async def command(self, command, *args, **kwargs):
        if command == 'ping':
            self.client.ping_count += 1
            if self.client.fail_next_ping:
                self.client.fail_next_ping = False
                self.client.ping_failures += 1
                raise OperationFailure('server unavailable', code=91)
            if not self.client.ping_ok:
                self.client.ping_failures += 1
                raise OperationFailure('server unavailable', code=91)
        return {'ok': 1}


class FakeMongoClient:
    def __init__(self):
        self.docs = {}
        self.gridfs = {}
        self.databases = {}
        self.dropped_databases = []
        self.admin = FakeAdmin(self)
        self.ping_ok = True
        self.fail_next_ping = False
        self.ping_count = 0
        self.ping_failures = 0
        self.close_count = 0

    def __getitem__(self, name):
        if name not in self.databases:
            self.databases[name] = FakeAsyncDatabase(name, self)
        return self.databases[name]

    async def drop_database(self, name):
        self.dropped_databases.append(str(name))
        self.databases.pop(str(name), None)

    def close(self):
        self.close_count += 1
