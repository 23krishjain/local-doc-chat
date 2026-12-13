# Day 20: composed answers in the library API, UI and CLI

Problem: the extractive composer (Day 19) only existed as a function and a
one-PDF CLI. The library, which is what a user actually runs, still returned a
single excerpt. The work was reachable from a test, not from the app.

What changed
- `Library.ask(..., compose=True, max_claims=3)` adds a `composed` block:
  composer name, status, claims, and the warning. Each claim is a verbatim
  sentence copied from one citation and carries that citation's `page` and
  `source_sha256`, plus the `passage` number it came from.
- FastAPI `POST /ask`: `compose` (bool, default false) and `max_claims` (1-10).
  Pydantic rejects a non-boolean `compose` and out-of-range `max_claims` with
  the usual 422.
- Stdlib UI `POST /library/ask`: `compose=true|false` and `max_claims`, both
  validated; anything else is a 400, never a silent default.
- Browser UI: a *compose* checkbox, and a renderer that lists the claims with
  page and document prefix, using text nodes only. Screenshot-checked in
  headless Chrome against a real store (`samples/policy.pdf`).
- CLI: `ask STORE "question" --compose [--max-claims N]`.
- 12 new tests (239 total): composition mapping and abstention, the
  `compose=True` always-returns-a-block contract, option validation, and the
  API/UI passthrough and 400s.

Decisions worth defending
- Composition only ever sees the passages that already passed the gate. The
  composer is not allowed to look at `nearest_evidence` or the wider index, so
  "compose" can change how an answer reads, never what counts as evidence.
- `composed` is present whenever `compose=True`, including when the gate
  abstained (`status: abstained`, empty claims). A conditional field would make
  every client write two branches for one question.
- The composed warning is not the model-path warning. On this path the claim
  text IS the quote, so the honest caveat is different: the quote is verbatim,
  but it can still be a sentence that does not answer the question. Copying the
  model warning would have claimed a gap that does not exist here.
- Off by default everywhere. The excerpt view is what the earlier tests and the
  README describe, and composition is a second reading of the same evidence,
  not a replacement.

Interview questions this prepares
- Why not compose from the whole index instead of the citations? Because the
  gate is the safety property. Composing over everything would quietly turn a
  deliberate abstention into an answer.
- What does the composed block add over the citation list? It answers "which
  sentence should I read", while the citation list answers "where did this come
  from". Both are kept, and each claim points back into the citation it came
  from by page and hash.

Not done: a real LLM composer in the app (the Ollama path still has no real
model run here), any answer-quality evaluation of composition (there is still no
answer-level benchmark, only retrieval and gate measurements), and no
deployment: this is a local app.
