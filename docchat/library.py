"""Content-addressed multi-document library with a persistent vector cache.

Each document is named by the SHA-256 of its exact bytes, never a filename. The
on-disk cache is only a cache: it is trusted when it reproduces the freshly
parsed chunks and the current model exactly, otherwise the document is
re-embedded. Cache files contain extracted text, so keep the store directory as
private as the documents themselves. Local trusted inputs; not a server.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

from .answer import (DEFAULT_MIN_SCORE, DEFAULT_CE_MIN_SCORE, Citation,
                     build_answer, check_min_score)
from .pdf import Chunk, DocumentError, chunk_document, read_pdf
from .search import Index, LocalEmbedder, MODEL, unit

# 2: sentence chunks replace the 500-character window, so caches written by the
# older chunking are rebuilt on open instead of being trusted.
CACHE_VERSION = 2
MAX_TOTAL_CHUNKS = 5000
MAX_CACHE_FILE_BYTES = 50 * 1024 * 1024
HASH_RE = re.compile(r'[0-9a-f]{64}')


class CacheMiss(Exception):
    """Persisted vectors could not be trusted; recompute them."""


EXTRACTIVE_WARNING = ('Each sentence is quoted verbatim from a cited passage; nothing is '
                      'paraphrased. A quoted sentence can still be one that does not answer '
                      'the question.')


def compose_answer(question, answer, *, max_claims=3):
    """Compose a readable answer from an ask() result, offline and extractively.

    Only the passages that already passed the abstention gate are candidates, so
    composition can never widen what counts as evidence. Each claim is a
    verbatim sentence copied from one citation and carries that citation's page
    and document hash. The extractive composer routes its own output through the
    same verbatim-quote check a model's output would get, so a claim that reaches
    this result has already been checked against its passage.
    """
    from .generate import extractive
    citations = answer.get('citations') or []
    if not citations:
        return {'composer': 'extractive', 'status': 'abstained', 'claims': [],
                'warning': EXTRACTIVE_WARNING}
    grounded = extractive(question, [c['text'] for c in citations],
                          max_claims=max_claims)
    claims = []
    for claim in grounded.claims:
        source = citations[claim['source'] - 1]
        claims.append({'text': claim['text'], 'quote': claim['quote'],
                       'passage': claim['source'], 'page': source['page'],
                       'source_sha256': source['source_sha256']})
    return {'composer': 'extractive', 'status': grounded.status, 'claims': claims,
            'warning': EXTRACTIVE_WARNING}


def check_hash(value):
    if not isinstance(value, str) or not HASH_RE.fullmatch(value):
        raise ValueError('document id must be a lowercase SHA-256 hex digest')
    return value


class Library:
    def __init__(self, store_dir, embedder=None, cache_dir=None, offline=False, ocr=False, reranker=None):
        self.ocr = ocr
        self.store = Path(store_dir)
        self._embedder = embedder
        self.cache_dir = cache_dir
        self.offline = offline
        self._reranker = reranker  # object with .scores(query, passages); default loads CrossEncoder lazily

    def embedder(self):
        if self._embedder is None:
            self._embedder = LocalEmbedder(self.cache_dir, self.offline)
        return self._embedder

    def reranker(self):
        if self._reranker is None:
            from .rerank import CrossEncoder
            self._reranker = CrossEncoder(self.cache_dir, self.offline)
        return self._reranker

    def _path(self, sha):
        return self.store / (check_hash(sha) + '.json')

    def _vstore_path(self):
        return self.store / 'vectors.sqlite3'

    def _vstore(self, dim=None):
        """Open the shared SQLite vector store. dim is required only when the
        store file does not exist yet (first embed); an existing store knows
        its own dimension."""
        from .vectorstore import VectorStore
        path = self._vstore_path()
        if dim is None:
            dim = VectorStore.stored_dim(path)
            if dim is None:
                raise DocumentError('vector store missing and no dimension given')
        return VectorStore(path, dim)

    def _read_cache(self, path):
        """Validated cache payload, or CacheMiss. Never trust blindly."""
        try:
            if path.stat().st_size > MAX_CACHE_FILE_BYTES:
                raise CacheMiss('cache file exceeds the size cap')
            payload = json.loads(path.read_text())
        except CacheMiss:
            raise
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            raise CacheMiss('cache unreadable')
        if not isinstance(payload, dict) or payload.get('version') != CACHE_VERSION:
            raise CacheMiss('unsupported cache version')
        if payload.get('model') != MODEL:
            raise CacheMiss('cache was embedded with a different model')
        sha = path.stem
        if not HASH_RE.fullmatch(sha) or payload.get('source_sha256') != sha:
            raise CacheMiss('cache id mismatch')
        raw = payload.get('chunks')
        if not isinstance(raw, list):
            raise CacheMiss('cache chunks malformed')
        chunks, vectors = [], []
        for entry in raw:
            if not isinstance(entry, dict):
                raise CacheMiss('cache chunk entry malformed')
            page, start, end = entry.get('page'), entry.get('start'), entry.get('end')
            text, vector = entry.get('text'), entry.get('vector')
            if (type(page) is not int or type(start) is not int
                    or type(end) is not int or not isinstance(text, str)
                    or not isinstance(vector, list)
                    or page < 1 or start < 0 or end < start):
                raise CacheMiss('cache chunk fields invalid')
            try:
                vectors.append(unit(vector))
            except (ValueError, TypeError):
                raise CacheMiss('cache vector invalid')
            chunks.append(Chunk(page, start, end, text, sha))
        meta = {'version': CACHE_VERSION, 'model': MODEL, 'source_sha256': sha,
                'pages': payload.get('pages'),
                'no_text_pages': payload.get('no_text_pages') or [],
                'ocr_pages': payload.get('ocr_pages') or [],
                'extraction': payload.get('extraction', 'text')}
        return {'meta': meta, 'chunks': chunks, 'vectors': vectors}

    def _cached_chunk_total(self):
        total = 0
        if self.store.is_dir():
            for path in self.store.glob('*.json'):
                if not HASH_RE.fullmatch(path.stem):
                    continue
                try:
                    total += len(self._read_cache(path)['chunks'])
                except CacheMiss:
                    continue  # corrupt entries get repaired on their next add
        return total

    def add_bytes(self, data):
        """Add one PDF's bytes; embed only when the cache cannot be trusted."""
        if len(data) > 20 * 1024 * 1024:
            raise DocumentError('PDF exceeds the input size limit')
        digest = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory(prefix='docchat-lib-') as tmp:
            snapshot = Path(tmp) / 'source.pdf'
            snapshot.write_bytes(data)
            pages = read_pdf(snapshot)
            ocr_pages = []
            if self.ocr:
                from .ocr import fill_textless_pages
                pages, ocr_pages = fill_textless_pages(snapshot, pages)
        chunks = chunk_document(pages, source=digest)
        meta = {'version': CACHE_VERSION, 'model': MODEL, 'source_sha256': digest,
                'pages': len(pages),
                'extraction': 'tesseract-eng-v1' if self.ocr else 'text',
                'ocr_pages': ocr_pages,
                'no_text_pages': [p.page for p in pages if p.status == 'no_text']}
        old_count = 0
        try:
            old_count = len(self._read_cache(self._path(digest))['chunks'])
        except CacheMiss:
            pass
        if self._cached_chunk_total() - old_count + len(chunks) > MAX_TOTAL_CHUNKS:
            raise DocumentError('library exceeds the total chunk limit')
        try:
            cache = self._read_cache(self._path(digest))
            cached = cache['chunks']
            if (cache['meta']['extraction'] == meta['extraction']
                    and [(c.page, c.start, c.end, c.text) for c in cached] ==
                    [(c.page, c.start, c.end, c.text) for c in chunks]):
                if cached:
                    # Trusted cache, but the shared store may miss this
                    # document (e.g. it was removed and re-added).
                    self._ensure_store_rows(digest, cached, cache['vectors'])
                return dict(meta, chunks=len(chunks), embedded=False)
        except (CacheMiss, OSError):
            pass
        vectors = []
        if chunks:
            raw = self.embedder().embed([c.text for c in chunks])
            if len(raw) != len(chunks):
                raise RuntimeError('embedding count does not match chunks')
            vectors = [list(unit(v)) for v in raw]
            Index(chunks, vectors=vectors)
        self.store.mkdir(parents=True, exist_ok=True)
        payload = dict(meta, chunks=[{'page': c.page, 'start': c.start,
                                      'end': c.end, 'text': c.text, 'vector': v}
                                     for c, v in zip(chunks, vectors)])
        target = self._path(digest)
        fd, tmpname = tempfile.mkstemp(dir=str(self.store), prefix='.tmp-')
        try:
            with os.fdopen(fd, 'w') as stream:
                json.dump(payload, stream)
            os.replace(tmpname, target)
        except BaseException:
            try:
                os.unlink(tmpname)
            except OSError:
                pass
            raise
        if chunks:
            # The shared store is the query-time source of vectors. Re-embedding
            # (changed extraction) replaces the document's old chunk keys.
            store = self._vstore(dim=len(vectors[0]))
            store.delete_document(digest)
            store.add(digest, [
                ('%s:%d:%d' % (digest, c.start, c.end), c.text, v,
                 {'page': c.page, 'start': c.start, 'end': c.end})
                for c, v in zip(chunks, vectors)])
        return dict(meta, chunks=len(chunks), embedded=True)

    def _ensure_store_rows(self, digest, chunks, vectors):
        """Store rows from already-cached vectors, only if the store lacks
        this document. No embedding happens here."""
        from .vectorstore import VectorStore
        dim = VectorStore.stored_dim(self._vstore_path()) or len(vectors[0])
        store = self._vstore(dim=dim)
        if store.has_document(digest):
            return
        store.add(digest, [
            ('%s:%d:%d' % (digest, c.start, c.end), c.text, v,
             {'page': c.page, 'start': c.start, 'end': c.end})
            for c, v in zip(chunks, vectors)])

    def documents(self):
        if not self.store.is_dir():
            return []
        result = []
        for path in sorted(self.store.glob('*.json')):
            if not HASH_RE.fullmatch(path.stem):
                raise DocumentError(f'unexpected cache filename: {path.name}')
            try:
                data = self._read_cache(path)
            except CacheMiss as exc:
                raise DocumentError(f'corrupt cache file {path.name}: re-add the document ({exc})')
            result.append({'source_sha256': path.stem,
                           'pages': data['meta']['pages'],
                           'chunks': len(data['chunks']),
                           'no_text_pages': data['meta']['no_text_pages'],
                           'ocr_pages': data['meta']['ocr_pages']})
        return result

    def index(self, embedder=None):
        """Merged index from validated persistence. Per-document JSON caches
        remain the provenance record: every cache is validated on each open
        (corrupt or tampered caches fail loudly; re-add to repair), and only
        documents with valid provenance are queryable. Vectors come from the
        shared SQLite store; libraries added before the store existed are
        migrated from their JSON caches on first open (vectors are already in
        the caches, so no embedder is needed). An embedder is required only to
        embed new queries, not to load persisted document vectors."""
        if not self.store.is_dir():
            return Index([], None)
        from .vectorstore import VectorStore
        provenance = {}
        for path in sorted(self.store.glob('*.json')):
            if not HASH_RE.fullmatch(path.stem):
                raise DocumentError(f'unexpected cache filename: {path.name}')
            try:
                data = self._read_cache(path)
            except CacheMiss as exc:
                raise DocumentError(f'corrupt cache file {path.name}: re-add the document ({exc})')
            provenance[path.stem] = data
        if VectorStore.stored_dim(self._vstore_path()) is None:
            self._migrate_caches_to_store()
        dim = VectorStore.stored_dim(self._vstore_path())
        if dim is None:  # no documents at all
            return Index([], None)
        store = self._vstore(dim=dim)
        chunks, vectors = [], []
        for key, doc, text, vector, meta in store.rows():
            if doc not in provenance:
                continue  # no valid provenance: not queryable (remove() cleans up)
            try:
                page, start, end = int(meta['page']), int(meta['start']), int(meta['end'])
            except (KeyError, TypeError, ValueError):
                raise DocumentError('vector store row %s lacks chunk offsets; re-add the document' % key)
            chunks.append(Chunk(page, start, end, text, doc))
            vectors.append(unit(vector))
        if len(chunks) > MAX_TOTAL_CHUNKS:
            raise DocumentError('library exceeds the total chunk limit')
        return Index(chunks, embedder, vectors=vectors)

    def _migrate_caches_to_store(self):
        """One-time import of JSON-cache vectors into the shared store."""
        pending = []
        for path in sorted(self.store.glob('*.json')):
            if not HASH_RE.fullmatch(path.stem):
                continue
            try:
                data = self._read_cache(path)
            except CacheMiss:
                continue  # corrupt entries get repaired on their next add
            pending.append((path.stem, data))
        if not pending:
            return
        dim = len(pending[0][1]['vectors'][0]) if pending[0][1]['vectors'] else None
        store = None
        for sha, data in pending:
            if not data['vectors']:
                continue
            if store is None:
                store = self._vstore(dim=len(data['vectors'][0]))
            store.add(sha, [
                ('%s:%d:%d' % (sha, c.start, c.end), c.text, v,
                 {'page': c.page, 'start': c.start, 'end': c.end})
                for c, v in zip(data['chunks'], data['vectors'])])

    @staticmethod
    def _bound(citation, matches):
        """A citation must quote a retrieved match AND its owning document."""
        return any(citation.page == m.page and citation.start == m.start
                   and citation.end == m.end and citation.text == m.text
                   and citation.score == m.score
                   and m.source == citation.source_sha256 for m in matches)

    def ask(self, question, min_score=DEFAULT_MIN_SCORE, k=3, method='dense',
            rerank=False, gate='cosine', ce_min_score=DEFAULT_CE_MIN_SCORE,
            compose=False, max_claims=3):
        threshold = check_min_score(min_score)
        if type(compose) is not bool:
            raise ValueError('compose must be true or false')
        if type(max_claims) is not int or not 1 <= max_claims <= 10:
            raise ValueError('max_claims must be 1-10')
        if gate not in ('cosine', 'ce'):
            raise ValueError("gate must be 'cosine' or 'ce'")
        if isinstance(ce_min_score, bool) or not isinstance(ce_min_score, (int, float)) \
                or not math.isfinite(float(ce_min_score)):
            raise ValueError('ce_min_score must be a finite number')
        if gate == 'ce' and not rerank:
            raise ValueError("gate 'ce' needs rerank=True so the cross-encoder runs")
        index = self.index()
        if index.chunks:
            index.embedder = self.embedder()
        if method not in ('dense', 'bm25', 'hybrid'):
            raise ValueError("method must be 'dense', 'bm25' or 'hybrid'")
        if type(rerank) is not bool:
            raise ValueError('rerank must be true or false')
        scorer = self.reranker().scores if rerank and index.chunks else None
        matches = index.search(question, k, method=method, rerank=scorer, rerank_depth=max(k, 30))
        ce_score = None
        if gate == 'ce' and matches:
            ce_score = float(scorer(question, [matches[0].text])[0])
            if ce_score < float(ce_min_score):
                # Cross-encoder abstention: the dense-cosine gate is bypassed.
                return {'documents': len(self.documents()), 'chunks': len(index.chunks),
                        'method': method, 'rerank': rerank, 'gate': gate,
                        'ce_score': ce_score, 'ce_min_score': float(ce_min_score),
                        'status': 'insufficient_evidence', 'question': question,
                        'citations': [],
                        'nearest_evidence': [{**asdict(m), 'below_threshold': True}
                                             for m in matches],
                        'min_score': None}
        answer = build_answer(question, matches, '', 0.0 if gate == 'ce' else threshold)
        for citation in answer['citations']:
            if not self._bound(Citation(**citation), matches):
                raise RuntimeError('internal citation failed validation')
        result = {'documents': len(self.documents()), 'chunks': len(index.chunks),
                  'method': method, 'rerank': rerank, 'gate': gate,
                  'ce_score': ce_score,
                  'ce_min_score': float(ce_min_score) if gate == 'ce' else None,
                  **answer}
        if compose:
            result['composed'] = compose_answer(question, result, max_claims=max_claims)
        return result

    def remove(self, sha):
        path = self._path(sha)  # validates before any filesystem use
        removed = False
        if path.exists():
            path.unlink()
            removed = True
        from .vectorstore import VectorStore
        if VectorStore.stored_dim(self._vstore_path()) is not None:
            self._vstore().delete_document(sha)
        return removed


def main():
    parser = argparse.ArgumentParser(description='Content-addressed local PDF library with cited answers. Trusted local inputs only.')
    sub = parser.add_subparsers(dest='command', required=True)
    p_add = sub.add_parser('add', help='Add PDFs to the library')
    p_add.add_argument('store')
    p_add.add_argument('pdfs', nargs='+')
    p_add.add_argument('--cache-dir')
    p_add.add_argument('--offline', action='store_true')
    p_add.add_argument('--ocr', action='store_true', help='OCR textless pages using local Tesseract English')
    p_list = sub.add_parser('list', help='List documents')
    p_list.add_argument('store')
    p_ask = sub.add_parser('ask', help='Ask across the whole library')
    p_ask.add_argument('store')
    p_ask.add_argument('question')
    p_ask.add_argument('--k', type=int, default=3)
    p_ask.add_argument('--min-score', type=float, default=DEFAULT_MIN_SCORE)
    p_ask.add_argument('--method', choices=('dense', 'bm25', 'hybrid'), default='dense')
    p_ask.add_argument('--no-rerank', dest='rerank', action='store_false',
                       help='Skip the cross-encoder rerank (default is to rerank: it measured '
                            '12/31 vs 15/31 evidence in the answer, and costs about 0.4 s per query)')
    p_ask.set_defaults(rerank=True)
    p_ask.add_argument('--gate', choices=('cosine', 'ce'), default='cosine',
                       help="Evidence gate: dense cosine (default) or the cross-encoder score ('ce' needs the rerank step; conservative, abstains often)")
    p_ask.add_argument('--ce-min-score', type=float, default=DEFAULT_CE_MIN_SCORE)
    p_ask.add_argument('--compose', action='store_true',
                       help='Compose an answer from the cited sentences (offline, no model)')
    p_ask.add_argument('--max-claims', type=int, default=3,
                       help='Most sentences to include when composing (1-10)')
    p_ask.add_argument('--cache-dir')
    p_ask.add_argument('--offline', action='store_true')
    p_rm = sub.add_parser('remove', help='Remove a document by its SHA-256')
    p_rm.add_argument('store')
    p_rm.add_argument('sha256')
    args = parser.parse_args()
    try:
        if args.command == 'add':
            lib = Library(args.store, cache_dir=args.cache_dir, offline=args.offline, ocr=args.ocr)
            added = []
            for name in args.pdfs:
                with open(name, 'rb') as stream:
                    data = stream.read(20 * 1024 * 1024 + 1)
                added.append(dict(file=name, **lib.add_bytes(data)))
            out = {'added': added}
        elif args.command == 'list':
            out = {'documents': Library(args.store).documents()}
        elif args.command == 'ask':
            if not 1 <= args.k <= 20:
                parser.error('k must be between 1 and 20')
            lib = Library(args.store, cache_dir=args.cache_dir, offline=args.offline)
            out = lib.ask(args.question, args.min_score, args.k,
                          method=args.method, rerank=args.rerank,
                          gate=args.gate, ce_min_score=args.ce_min_score,
                          compose=args.compose, max_claims=args.max_claims)
        else:
            out = {'removed': Library(args.store).remove(args.sha256)}
    except (DocumentError, OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f'Library failed ({type(exc).__name__}); check inputs, store and model cache. No partial results produced.', file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
