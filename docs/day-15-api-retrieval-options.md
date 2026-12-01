# Day 15: hybrid and rerank in the API

- `Index.search(..., rerank=scorer)`, `Library.ask(method, rerank)`, `/ask` fields
  `method` and `rerank` (strict validation, defaults unchanged). 6 new tests plus
  one real-model end-to-end HTTP test (skipped without a model cache).
- Library takes an injectable reranker; the real cross-encoder loads only when
  `rerank` is requested on a non-empty library.
- Known gap: the evidence gate is dense-cosine based and was not re-tuned for
  hybrid/rerank. No evaluation of gate accuracy per mode exists.
- Not done: browser UI controls, vector store/generation/agent wiring.
