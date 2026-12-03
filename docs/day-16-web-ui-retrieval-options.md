# Day 16: hybrid and rerank in the browser UI and CLI

- The library web UI gained a retrieval dropdown (`dense` default, `bm25`,
  `hybrid`) and a cross-encoder rerank checkbox; the ask handler passes both
  through to `Library.ask`, and the rendered answer names the mode used.
- `POST /library/ask` (stdlib UI) validates `method` (`dense`/`bm25`/`hybrid`)
  and `rerank` (`true`/`false`); query parsing now keeps blank values, so an
  explicit empty option is a 400, not a silent default.
- CLI parity: `python -m docchat.library ask STORE QUESTION --method hybrid --rerank`.
- 3 new tests (pass-through, 400s, page controls), plus the existing suite:
  204 tests, 3 skipped without a cached model.
- Known gap, unchanged from Day 15: the abstention gate is dense-cosine based
  and was not re-tuned for hybrid/rerank, so non-default modes can abstain on
  a lexically strong top passage. The UI surfaces this only through the
  existing "insufficient evidence" copy.
- Not done: vector store, grounded generation and agent loop are still not
  wired into the API or UI.
