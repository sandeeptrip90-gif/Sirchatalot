'''
Optional one-off migration from the legacy SQLite/ChromaDB/local-files storage
into MongoDB. Idempotent: deterministic keys make repeated runs safe, and the
original files/database are never modified or deleted.

    python -m sirchatalot.migrate_to_mongodb
    python -m sirchatalot.migrate_to_mongodb --sqlite ./data/db.sqlite3 \
        --chromadb ./data/files/chromadb --files-dir ./data/files
'''

import argparse
import asyncio
import json
import os
from collections import defaultdict

from sirchatalot.db import Database, registry_key
from sirchatalot.logging_setup import get_logger

logger = get_logger('migration')

DEFAULT_SQLITE = './data/db.sqlite3'
DEFAULT_CHROMADB = './data/files/chromadb'
DEFAULT_FILES_DIR = './data/files'


async def _tables(conn):
    cursor = await conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")
    return {row[0] for row in await cursor.fetchall()}


async def _rows(conn, table: str):
    async with conn.execute(f'SELECT * FROM {table}') as cursor:
        return [dict(row) for row in await cursor.fetchall()]


async def migrate_sqlite(db: Database, path: str, counts: dict) -> None:
    if not os.path.exists(path):
        logger.info('No SQLite database at %s, skipping', path)
        return
    import aiosqlite

    # read-only URI: the migration must never change the source database
    uri = f'file:{os.path.abspath(path)}?mode=ro'
    async with aiosqlite.connect(uri, uri=True) as conn:
        conn.row_factory = aiosqlite.Row
        existing = await _tables(conn)
        for table in ('users', 'chat_history', 'stats', 'files', 'meta', 'memories',
                      'rate_events'):
            if table in existing:
                counts[f'sqlite.{table}'] = len(await _rows(conn, table))

        if 'users' in existing:
            for row in await _rows(conn, 'users'):
                fields = {k: row[k] for k in ('selected_model', 'style_name',
                                              'full_name', 'username')
                          if k in row}
                if 'disabled_tools' in row and row['disabled_tools']:
                    try:
                        fields['disabled_tools'] = json.loads(row['disabled_tools'])
                    except ValueError:
                        pass
                await db.collection('users').update_one(
                    {'_id': row['user_id']}, {'$set': fields}, upsert=True)

        if 'chat_history' in existing:
            for row in await _rows(conn, 'chat_history'):
                await db.collection('chat_history').update_one(
                    {'_id': row['user_id']},
                    {'$set': {'messages': json.loads(row['messages_json']),
                              'updated_at': row.get('updated_at')}}, upsert=True)

        if 'stats' in existing:
            keys = ('messages_sent', 'voice_messages_sent', 'speech2text_seconds',
                    'prompt_tokens', 'completion_tokens', 'images_generated', 'cost_usd')
            for row in await _rows(conn, 'stats'):
                await db.collection('stats').update_one(
                    {'_id': row['user_id']},
                    {'$set': {k: row.get(k, 0) for k in keys}}, upsert=True)

        if 'files' in existing:
            for row in await _rows(conn, 'files'):
                await db.upsert_file(row['owner'], row['filename'], row.get('summary'),
                                     bool(row.get('processed')))

        if 'meta' in existing:
            for row in await _rows(conn, 'meta'):
                await db.set_meta(row['key'], row.get('value'))

        if 'memories' in existing:
            for row in await _rows(conn, 'memories'):
                await db.collection('memories').update_one(
                    {'user_id': row['user_id'], 'id': row['id']},
                    {'$set': {'content': row['content'],
                              'created_at': row.get('created_at')}}, upsert=True)

        if 'rate_events' in existing:
            for row in await _rows(conn, 'rate_events'):
                await db.collection('rate_events').update_one(
                    {'_id': f"{row['user_id']}:{row['ts']}"},
                    {'$set': {'user_id': row['user_id'], 'ts': row['ts']}},
                    upsert=True)


async def migrate_chromadb(db: Database, path: str, embeddings, counts: dict) -> None:
    if not os.path.isdir(path):
        logger.info('No ChromaDB directory at %s, skipping', path)
        return
    import chromadb

    client = chromadb.PersistentClient(path=path)
    try:
        collection = client.get_collection('files', embedding_function=None)
    except Exception:
        logger.info('No ChromaDB "files" collection found, skipping')
        return
    result = collection.get(include=['documents', 'metadatas', 'embeddings'])
    vectors = result.get('embeddings')
    if vectors is None and embeddings is not None:
        vectors = await embeddings.get_embeddings(result.get('documents') or [])
    per_document = defaultdict(int)
    inserted = 0
    for index, chunk_id in enumerate(result.get('ids') or []):
        meta = (result.get('metadatas') or [{}])[index] or {}
        owner = str(meta.get('user_id', 'common'))
        filename = meta.get('filename')
        if not filename:
            continue
        embedding = vectors[index] if vectors is not None and index < len(vectors) else None
        doc = {
            'owner': owner,
            'filename': filename,
            'document_id': registry_key(owner, filename),
            'chunk_number': int(meta.get('chunk_number') or index + 1),
            'text': (result.get('documents') or [])[index],
            'embedding': [float(v) for v in embedding] if embedding is not None else [],
            'created_at': db._now(),
        }
        res = await db.collection('rag_chunks').update_one(
            {'_id': f'chroma:{chunk_id}'}, {'$set': doc}, upsert=True)
        inserted += res.upserted_id is not None
        per_document[(owner, filename)] += 1
    for (owner, filename), count in per_document.items():
        await db.set_rag_document(owner, filename, chunk_count=count,
                                  source='migration', replace=False)
    counts['chromadb.chunks'] = len(result.get('ids') or [])
    counts['chromadb.inserted'] = inserted


async def migrate_local_documents(db: Database, files_dir: str, counts: dict) -> None:
    if not os.path.isdir(files_dir):
        logger.info('No local upload directory at %s, skipping', files_dir)
        return
    inserted = 0
    for owner in sorted(os.listdir(files_dir)):
        owner_dir = os.path.join(files_dir, owner)
        if not os.path.isdir(owner_dir) or owner == 'chromadb':
            continue
        for name in sorted(os.listdir(owner_dir)):
            path = os.path.join(owner_dir, name)
            if not os.path.isfile(path):
                continue
            with open(path, 'rb') as f:
                data = f.read()
            if await db.get_document(owner, name) is None:
                await db.put_document(owner, name, data, source='migration')
                inserted += 1
            await db.set_rag_document(owner, name, source='migration', replace=False)
    counts['gridfs.inserted'] = inserted


async def migrate_legacy_lists(db: Database, counts: dict) -> None:
    for kind, path in (('whitelist', './data/whitelist.txt'),
                       ('banlist', './data/banlist.txt')):
        if not os.path.exists(path):
            continue
        try:
            with open(path, encoding='utf-8') as f:
                legacy = {line.strip() for line in f if line.strip()}
        except OSError:
            continue
        await db.set_id_set(kind, await db.get_id_set(kind) | legacy)
        counts[f'legacy.{kind}'] = len(legacy)


async def migrate(sqlite_path: str = DEFAULT_SQLITE,
                  chromadb_path: str = DEFAULT_CHROMADB,
                  files_dir: str = DEFAULT_FILES_DIR,
                  db: Database | None = None, embeddings=None) -> dict:
    '''Transfer legacy data into MongoDB. Returns per-source row counts.'''
    owns_db = db is None
    if db is None:
        db = Database()
        await db.connect()
    counts = defaultdict(int)
    try:
        await migrate_sqlite(db, sqlite_path, counts)
        if embeddings is None:
            try:
                from sirchatalot.config import load_config
                from sirchatalot.files.embeddings import make_embeddings_engine
                cfg = load_config()
                if cfg.files is not None:
                    embeddings = make_embeddings_engine(
                        cfg.files.embeddings, proxy=cfg.proxies.llm)
            except Exception:
                logger.info('Embeddings engine unavailable; migrating existing vectors only')
        await migrate_chromadb(db, chromadb_path, embeddings, counts)
        await migrate_local_documents(db, files_dir, counts)
        await migrate_legacy_lists(db, counts)
    finally:
        if owns_db:
            await db.close()
    return dict(counts)


def main() -> int:
    parser = argparse.ArgumentParser(description='Migrate legacy data to MongoDB')
    parser.add_argument('--sqlite', default=DEFAULT_SQLITE)
    parser.add_argument('--chromadb', default=DEFAULT_CHROMADB)
    parser.add_argument('--files-dir', default=DEFAULT_FILES_DIR)
    args = parser.parse_args()
    try:
        counts = asyncio.run(migrate(args.sqlite, args.chromadb, args.files_dir))
    except Exception as exc:
        # never print the exception object: it may contain a connection string
        print(f'Migration failed ({type(exc).__name__}). Check MONGODB_URI and logs.')
        return 1
    print('Migration finished. Original files were left untouched.')
    for key, value in sorted(counts.items()):
        print(f'  {key}: {value}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
