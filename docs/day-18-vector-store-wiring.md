# Day 18: the vector store becomes the library's query persistence

Problem: the Day 11 SQLite vector store was an evaluated standalone
component, but the Library still rebuilt its index by re-reading and
re-validating every per-document JSON cache on every open.

What changed
- `vectorstore.py` items gain a JSON `meta` column (page/start/end offsets),
  migrated for older stores; `rows()` and `search()` expose it, and
  `has_document()` supports membership checks.
- `Library.add_bytes` writes chunks into `<store>/vectors.sqlite3` after a
  successful embed; changed extraction replaces the document's old rows.
- `Library.index()` reads vectors from the shared store. Pre-store libraries
  are migrated on first open from the vectors already in their JSON caches;
  no embedder is needed for the migration or for loading.
- `Library.remove()` deletes the document's store rows along with its cache.
- Trust model kept deliberately: the JSON caches remain the provenance
  record. Every cache is still validated on every open (corrupt or tampered
  caches fail loudly; re-add to repair), and store rows without valid cache
  provenance are excluded from the index.

Bug found by tests: a removed-then-re-added document returned
`embedded=False` from its trusted cache and was never restored to the store,
so it silently dropped out of query results. Fixed: the trusted-cache path
now restores missing store rows from the cached vectors, without re-embedding.

Interview questions this prepares
- Why keep the JSON caches if the store has everything? Provenance and
  validation live with the document (model, extraction mode, page metadata);
  the store is a derived query structure. One writer of record, one derived
  index.
- Why not search through the store's HNSW backend? The in-memory index owns
  BM25/hybrid/rerank; switching the dense path to approximate search would
  change results. Measured recall exists (Day 11) but the wiring is a
  separate decision.
- What happens on a partial crash between cache write and store write?
  The cache is written first; the next add sees the trusted cache and
  restores the store rows from it (the bug above, now the repair path).

Not done: HNSW as the query path, store compaction, deleting orphan rows
automatically (remove() handles the normal path).
