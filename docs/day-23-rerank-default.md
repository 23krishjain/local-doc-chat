# Day 23: rerank by default, with the cost measured

Day 22 measured the reranked path at 15/31 evidence in the answer against 12/31
without it. A better path that stays opt-in is a path nobody uses, so this slice
makes it the default in the app and measures what it costs.

What changed
- Library CLI: rerank is on, `--no-rerank` turns it off.
- Browser UI: the rerank checkbox is checked by default, and its label now says
  why and what it costs instead of just "slower".
- FastAPI `POST /ask`: `rerank` defaults to true; `"rerank": false` opts out.
- `Library.ask` keeps `rerank=False`. A library call should not quietly load a
  second model; the app surfaces are where a user expects the good default.

Measured cost (same 1156-chunk corpus, 46 questions, k=3, hybrid)

| step | mean | p50 | p95 |
| --- | --- | --- | --- |
| retrieval only | 24 ms | 21 ms | 34 ms |
| with cross-encoder rerank | 396 ms | 382 ms | 554 ms |

Added latency is about 0.37 s per question, a 16x increase on the retrieval step
and still well under a second end to end. Loading the cross-encoder costs 2.3 s
once per process when cached, plus a one-time model download the first time.

Why default it here and not everywhere
- Interactive: a user asking one question can spend 0.4 s for three more correct
  answers out of 31.
- Batch: an eval or an import job asking thousands of questions should not pay
  that silently, so the eval script keeps `--rerank` explicit and the Python API
  keeps `rerank=False`.
- The UI says the cost in the label rather than hiding it in a doc, because a
  checkbox that doubles the wait without saying so is the kind of thing that
  makes people distrust the whole app.

Verification
- 242 tests OK, including the updated default assertions (API default true, UI
  checkbox `checked`, `rerank=false` still honoured).
- CLI on the sample PDF: with rerank 2.4 s wall including the 2.3 s model load,
  with `--no-rerank` 0.5 s; same quoted answer both ways on a one-document store.
- Headless Chrome against a live store: both checkboxes render checked by
  default, and the composed answer comes back with page and document prefix.

Not done: no caching of rerank scores between identical questions, no adaptive
choice (rerank only when the top scores are close), and the latency numbers are
from this machine on 1156 chunks, not a benchmark.
