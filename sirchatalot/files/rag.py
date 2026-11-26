'''
RAG over uploaded files: chunking, MongoDB storage and semantic search.

Document chunks (text + embedding vector + owner + ordering) live in the
``rag_chunks`` collection; the originals live in GridFS. Retrieval uses Atlas
Vector Search when the cluster supports it and falls back to an application-side
cosine similarity scan otherwise (e.g. local MongoDB / Render free tier).
'''

import math
import os
import re
from dataclasses import dataclass

from sirchatalot.config import FilesConfig
from sirchatalot.db import (COMMON_USER, Database, VectorSearchUnavailable,
                            registry_key)
from sirchatalot.logging_setup import get_logger

logger = get_logger('rag')


@dataclass
class Hit:
    document: str
    filename: str
    distance: float


def cosine_distance(a: list[float], b: list[float]) -> float:
    '''Distance in [0, 2], compatible with the previous Chroma distance scale.'''
    if not a or not b or len(a) != len(b):
        return 1.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if not na or not nb:
        return 1.0
    return max(0.0, min(2.0, 1.0 - dot / (na * nb)))


class FilesRAG:
    def __init__(self, cfg: FilesConfig, embeddings, db: Database | None = None, *,
                 chromadb_path: str | None = None, index_name: str | None = None,
                 vector_search: str | None = None):
        '''
        ``chromadb_path`` is kept only for backwards compatibility with old
        callers: it is ignored, ChromaDB is no longer used for storage.
        '''
        self.cfg = cfg
        self.embeddings = embeddings
        self.db = db or Database()
        self.index_name = index_name or os.environ.get(
            'MONGODB_VECTOR_INDEX', 'sirchatalot_vector_index')
        mode = vector_search or os.environ.get('MONGODB_VECTOR_SEARCH', 'auto')
        if mode not in ('auto', 'on', 'off'):
            raise ValueError('MONGODB_VECTOR_SEARCH must be auto, on or off')
        self.vector_search_mode = mode
        self._vector_search_working = mode != 'off'

    def _owners(self, user_id) -> list[str]:
        return [str(user_id), COMMON_USER]

    async def process_text(self, text: str, user_id, filename: str) -> bool:
        '''Chunk text and store text + embeddings in MongoDB. Returns success.'''
        try:
            if not text or not text.strip():
                logger.warning('Empty text provided for file: %s', filename)
                return False
            chunks = chunk_text(text, self.cfg.chunk_size, self.cfg.overlap_percent)
            if not chunks:
                logger.warning('No chunks generated from file: %s', filename)
                return False
            try:
                vectors = await self.embeddings.get_embeddings(chunks)
            except Exception as exc:
                # Local-only deployments may have no embedding endpoint.
                # Store the text anyway and use lexical retrieval instead.
                logger.info('Embeddings unavailable (%s); storing text for '
                            'lexical retrieval', type(exc).__name__)
                vectors = [[] for _ in chunks]
            owner = str(user_id)
            document_id = registry_key(owner, filename)
            # re-uploading a file replaces its chunks instead of duplicating them
            await self.db.delete_chunks({'owner': owner, 'filename': filename})
            now = self.db._now()
            docs = [{
                'owner': owner,
                'filename': filename,
                'document_id': document_id,
                'chunk_number': i + 1,
                'text': chunk,
                'embedding': [float(v) for v in vector],
                'created_at': now,
            } for i, (chunk, vector) in enumerate(zip(chunks, vectors))]
            await self.db.insert_chunks(docs)
            await self.db.set_rag_document(
                owner, filename, chunk_count=len(docs), source='rag')
            logger.info('Processed %s into %s chunks (user %s)',
                        filename, len(docs), user_id)
            return True
        except Exception:
            logger.exception('Error processing text from %s', filename)
            return False

    async def semantic_search(self, text: str, user_id, n_results: int | None = None,
                              max_distance: float | None = None) -> list[Hit] | None:
        '''
        Search the user's and the common documents. Returns the n_results closest
        hits sorted by distance (filtered by max_distance), or None on error.
        '''
        n_results = n_results or self.cfg.search_results
        max_distance = max_distance if max_distance is not None else self.cfg.max_distance
        owners = self._owners(user_id)
        try:
            try:
                vector = await self.embeddings.get_embedding(text)
            except Exception as exc:
                logger.info('Query embeddings unavailable (%s); using '
                            'lexical retrieval', type(exc).__name__)
                vector = None
            candidates = []
            if vector and self._vector_search_working:
                try:
                    candidates = await self.db.vector_search(
                        vector, owners, n_results, self.index_name)
                except VectorSearchUnavailable:
                    if self.vector_search_mode == 'on':
                        raise
                    self._vector_search_working = False
                    logger.info('Atlas Vector Search unavailable; '
                                'using cosine similarity fallback')
            if not candidates:
                candidates = await self.db.find_chunks(owners)
            hits: list[Hit] = []
            for doc in candidates:
                embedding = doc.get('embedding')
                if vector and embedding:
                    distance = cosine_distance(vector, embedding)
                elif vector and doc.get('score') is not None:
                    distance = 1.0 - float(doc['score'])
                else:
                    distance = self._lexical_distance(text, doc.get('text', ''))
                    if distance is None:      # no term overlap at all
                        continue
                if distance <= max_distance:
                    hits.append(Hit(document=doc.get('text', ''),
                                    filename=doc.get('filename', 'unknown'),
                                    distance=distance))
            hits.sort(key=lambda h: h.distance)
            return hits[:n_results]
        except Exception:
            logger.exception('Error performing semantic search')
            return None

    @staticmethod
    def _lexical_distance(query: str, document: str) -> float | None:
        '''Token-overlap fallback for deployments without an embedding service.'''
        tokens = {t for t in re.findall(r'\w+', query.lower()) if len(t) > 2}
        if not tokens:
            return None
        body = {t for t in re.findall(r'\w+', document.lower()) if len(t) > 2}
        overlap = tokens & body
        if not overlap:
            return None
        return 1.0 - len(overlap) / len(tokens | body)

    async def read_file(self, user_id, filename: str, part: int = 1,
                        part_chars: int = 3000) -> tuple[str, int, int] | None:
        '''
        Read a file's text (reassembled from its chunks) page by page.
        Returns (text, part, total_parts) or None when the file is unknown.
        Only the owner (or the shared "common" owner) can read a document.
        '''
        try:
            chunks = await self.db.find_chunks(self._owners(user_id), filename)
            if not chunks:
                return None
            chunks.sort(key=lambda c: c.get('chunk_number', 0))
            text = '\n'.join(c.get('text', '') for c in chunks)
            parts = [text[i:i + part_chars] for i in range(0, len(text), part_chars)] or ['']
            part = max(1, min(part, len(parts)))
            return parts[part - 1], part, len(parts)
        except Exception:
            logger.exception('Error reading %s for user %s', filename, user_id)
            return None

    async def reset(self) -> None:
        '''Drop all vectors and document metadata (used when embeddings change).
        Original files in GridFS are kept so they can be re-embedded.'''
        await self.db.delete_chunks({})
        try:
            await self.db.collection('rag_documents').delete_many({})
        except Exception:
            logger.exception('Could not clear RAG document metadata')

    async def count(self) -> int:
        return await self.db.count_chunks()

    async def remove_file(self, user_id, filename: str) -> bool:
        owner = str(user_id)
        try:
            await self.db.delete_chunks({'owner': owner, 'filename': filename})
            await self.db.delete_rag_document(owner, filename)
            await self.db.delete_document(owner, filename)
            return True
        except Exception:
            logger.exception('Error removing %s for user %s', filename, user_id)
            return False

    async def remove_user(self, user_id) -> bool:
        owner = str(user_id)
        try:
            await self.db.delete_chunks({'owner': owner})
            await self.db.delete_rag_documents(owner)
            await self.db.delete_documents(owner)
            return True
        except Exception:
            logger.exception('Error removing texts for user %s', user_id)
            return False

    async def user_files(self, user_id) -> list[str] | None:
        try:
            docs = await self.db.list_rag_documents(str(user_id))
            return sorted({doc['filename'] for doc in docs if doc.get('filename')})
        except Exception:
            logger.exception('Error retrieving files for user %s', user_id)
            return None


def chunk_text(text: str, chunk_size: int, overlap_percent: float) -> list[str]:
    '''
    Split text into ~chunk_size character chunks at paragraph/sentence/word
    boundaries with overlap_percent overlap between consecutive chunks.
    '''
    overlap_size = int(chunk_size * overlap_percent)
    if chunk_size - overlap_size <= 0:
        raise ValueError(f'overlap {overlap_size} leaves no room in chunk_size {chunk_size}')

    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
    chunks: list[str] = []
    current = ''

    def flush():
        nonlocal current
        if current:
            chunks.append(current)
            current = _overlap_tail(current, overlap_size)

    for paragraph in paragraphs:
        if current and len(current) + len(paragraph) + 2 > chunk_size:
            flush()
        if len(paragraph) > chunk_size:
            # split an oversized paragraph by words
            if current:
                chunks.append(current)
                current = ''
            for word in paragraph.split():
                if current and len(current) + len(word) + 1 > chunk_size:
                    flush()
                current = f'{current} {word}' if current else word
        else:
            current = f'{current}\n\n{paragraph}' if current else paragraph
    if current:
        chunks.append(current)
    return chunks


def _overlap_tail(chunk: str, overlap_size: int) -> str:
    '''The trailing part of a chunk carried over into the next one, preferring
    sentence, then word boundaries.'''
    if overlap_size <= 0:
        return ''
    tail = chunk[-min(overlap_size, len(chunk)):]
    sentence = re.search(r'[.!?]\s+(?=[A-ZА-ЯЁ])', tail)
    if sentence:
        return tail[sentence.end():]
    word = re.search(r'\s+', tail)
    if word:
        return tail[word.end():]
    return tail
