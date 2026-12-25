# local-doc-chat

A local, single-user PDF evidence-Q&A tool. Add text PDFs or scanned printed
English PDFs, ask across a persistent document library, and read exact source
passages with physical page numbers and document SHA-256 citations. Includes
a browser UI, command-line tools and a FastAPI JSON API.

## Release scope

The **local PDF/scan evidence-Q&A portfolio release is implemented**. It uses
real CPU MiniLM embeddings and opt-in local Tesseract OCR. Answers are retrieved
quotes, not LLM-generated explanations. If the top similarity does not clear
the evidence threshold, the tool returns insufficient evidence.

The separate Ollama image client is experimental: its protocol tests pass,
but actual vision/chat inference and laptop GPU performance have **not** been
verified. This release does not claim a finished generative vision chatbot.
No public deployment, authentication, TLS, multi-user operation or production
hardening is included. Only use trusted local documents.

## Quick start

Python 3.10+. Create a virtual environment and install the full dependency set:

```sh
python -m venv .venv
# Linux/macOS:
. .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-all.txt
```

For scan OCR, separately install Tesseract with English language data and put
`tesseract` on PATH. On Debian/Ubuntu:

```sh
sudo apt-get install tesseract-ocr tesseract-ocr-eng
tesseract --version
```

Other platform instructions: https://tesseract-ocr.github.io/tessdoc/Installation.html
OCR was tested here with Tesseract 4.1.1, English data. Other versions and
platforms have not been tested in this project. Without it, omit `--ocr` and
use text-layer PDFs.

```sh
python -m docchat.web --library .docchat-library --ocr --cache-dir .cache/fastembed
```

Open **http://127.0.0.1:8765** on the same computer. Add
`samples/policy.pdf` and `samples/scanned-receipt.pdf`. Try:

- "What is the refund window for fees?" Expected: source passage on page 2,
  including the seven-day refund window.
- "What is the total on the receipt?" Expected: scanned receipt page 1,
  including `TOTAL: INR 180` after OCR.
- "What is the warranty period for the lunar module?" Expected: insufficient
  evidence on these fixtures.

The first embedding operation downloads the English MiniLM ONNX model
(about 90MB according to the runtime registry). Model download requests leave
the machine; document text is embedded locally, not sent to hosted inference.
For subsequent cache-only operation, use the same `--cache-dir` and add
`--offline`. Missing cached model files fail rather than silently use a cloud
service. Model weights are external and not committed.

The UI displays readable passages, citations, OCR warnings, missing-evidence
states and processing errors. Documents are shown by content-hash prefix,
not filename. Citations contain full hashes and character offsets. Removing
stored documents is available through the CLI, not a browser control.

## CLI and API

```sh
python -m docchat.library add .docchat-library samples/policy.pdf samples/scanned-receipt.pdf --ocr --cache-dir .cache/fastembed
python -m docchat.library list .docchat-library
python -m docchat.library ask .docchat-library 'What is the total on the receipt?' --offline --cache-dir .cache/fastembed
python -m docchat.library remove .docchat-library FULL_DOCUMENT_SHA256
python -m docchat.api --library .docchat-library --ocr --offline --cache-dir .cache/fastembed
```

API on `127.0.0.1:8000`:

| Method | Path | Input/result |
| --- | --- | --- |
| GET | `/health` | Liveness only, not model readiness |
| GET | `/documents` | Hashes, page/chunk counts, no-text/OCR page metadata |
| POST | `/documents` | Raw PDF bytes and correct Content-Length; 201 add metadata |
| POST | `/ask` | JSON question (1-2000 nonblank chars), strict integer k (1-20, default 3), optional `method` (`dense` default, `bm25`, `hybrid`) and boolean `rerank` (default false; loads the cross-encoder on first use) |

```sh
curl -X POST http://127.0.0.1:8000/documents --data-binary @samples/policy.pdf
curl -X POST http://127.0.0.1:8000/ask -H 'Content-Type: application/json' -d '{"question":"What is the refund window for fees?","k":3}'
```

Validation errors return 422 with field locations and constraint kinds, not
echoed submitted values. Pipeline errors return 422 with exception type only;
missing dependencies return 500. Missing/oversize/mismatched upload lengths
return 400. Actual streamed bytes are capped before full buffering, even when
a claimed Content-Length is too small. Blocking add work runs off the ASGI
event loop; library operations remain serialized by a shared process lock.
Docs/OpenAPI are disabled. No throughput claim follows from these choices.

Without `--library`, `python -m docchat.web` runs the earlier stateless,
single-upload UI. It does not use OCR. The lower-level `docchat.pdf`,
`docchat.render`, `docchat.search` and `docchat.answer` modules remain usable;
see the development notes for their narrower contracts.

## Architecture and provenance

```text
PDF bytes -> bounded text extraction -> optional OCR of textless pages
          -> physical-page chunks -> local MiniLM embeddings
          -> per-document JSON vector cache -> cosine retrieval
          -> evidence gate -> exact quote + page/offset/hash citations
```

- Documents are identified by SHA-256 of their bytes, never filenames.
- Re-adding compares current extraction/model/mode with stored chunks before
  reusing vectors. Changed extraction is re-embedded. OCR re-add still renders
  and recognizes the textless pages to validate that match.
- A restart loads cached vectors without embedding documents again. Cache
  files are trusted local state, not signed or safe against a malicious local
  writer. Corrupt caches fail loudly; re-add the original document to repair.
- Cache files contain extracted/OCR text and vectors, not the original PDFs.
  Protect and back up the directory like the documents. `.docchat-*/` is
  git-ignored. Do not commit private caches, model files or generated output.
- Citations bind to retrieved passages and their owning document hash. OCR
  offsets refer to recognized text, not image coordinates. Page numbers are
  physical 1-based PDF pages, which may differ from printed page labels.
- Quote fidelity and provenance do not prove the quote answers the question
  or that its contents are true. Open the original and check it.

### Retrieval options in the API (Day 15)

`POST /ask` now accepts `method` and `rerank` (also `Library.ask(..., method=, rerank=)`).
The defaults are the old behaviour, so existing callers are unchanged. The response
echoes the options used. Important caveat: the abstention gate still compares the
**dense cosine** of the top-ranked passage to `min_score`. After hybrid or rerank
ordering, a lexically strong passage with low cosine can sit first and cause an
abstention; the threshold was tuned for dense ranking only and has not been
re-tuned for the other modes. The generation and agent modules are still not
wired into the API or UI.
Tested with stub models and, when `DOCCHAT_MODEL_CACHE` is set, one end-to-end HTTP
test with the real MiniLM and cross-encoder on `samples/policy.pdf`.

### Retrieval options in the browser UI and CLI (Day 16)

The library web UI (`python -m docchat.web --library STORE`) now has a retrieval
dropdown (`dense` default, `bm25`, `hybrid`) and a cross-encoder rerank checkbox,
and the CLI ask takes `--method` and `--rerank`. The stdlib UI's
`POST /library/ask` accepts `method` (`dense`/`bm25`/`hybrid`) and `rerank`
(`true`/`false`) query parameters; an explicit empty or unknown value is a 400,
not a silent default. The rendered answer names the retrieval mode used. The
same dense-cosine abstention caveat from Day 15 applies to every non-default
choice, and the checkbox labels reranking as slower.

### Measuring the abstention gate (Day 17)

`eval/gate_eval.py` measures the gate on the hybrid-eval corpus with 31
answerable plus 15 unanswerable questions (`eval/gate-results.json`). The
findings, honestly: at the 0.34 default, every mode answers irrelevant
passages on this corpus (dense 28/46, hybrid 26/46, hybrid+rerank 25/46), and
**no** dense-cosine threshold separates answerable from unanswerable here, so
the Day 15 caveat cannot be fixed by re-tuning the number. The 0.34 default
stays, now with quantified evidence against trusting it on other corpora.

What could be shipped is a conservative alternative: `Library.ask(...,
gate='ce')` (needs `rerank=True`) gates on the cross-encoder score of the top
passage with `ce_min_score` default 8.0, the lowest measured point with zero
wrong answers on this corpus. It abstains on most answerable questions too
(1 of 7 relevant answered there), so it is a safety-first option, not a fix.
Available as CLI `--gate ce [--ce-min-score X]`, API fields `gate` and
`ce_min_score`, and the same web endpoint parameters. Responses echo `gate`,
`ce_score` and `ce_min_score`.

## Hybrid retrieval (BM25 + dense, reciprocal rank fusion)

`Index.search(question, k, method='dense'|'bm25'|'hybrid')`. Default stays
dense. BM25 is a stdlib implementation (`docchat/hybrid.py`); hybrid fuses the
dense and BM25 rankings by rank (RRF, k=60), never by raw score.

Measured with `eval/hybrid_eval.py` on four public arXiv papers (1156 chunks of
300 characters, 31 author-written questions, results in
`eval/hybrid-results.json`). A chunk counts as relevant only if it contains the
question's evidence string, so this is strict and understates answers spread
over several chunks.

| method | recall@1 | recall@3 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|---|
| dense (MiniLM) | 0.161 | 0.290 | 0.419 | 0.548 | 0.281 |
| BM25 | 0.194 | 0.355 | 0.452 | 0.677 | 0.319 |
| hybrid (RRF) | 0.226 | 0.387 | 0.452 | 0.548 | 0.350 |

| hybrid + cross-encoder rerank (top 30) | 0.226 | 0.484 | 0.581 | 0.677 | 0.380 |

The last row re-scores the 30 hybrid candidates with a local cross-encoder
(`Xenova/ms-marco-MiniLM-L-6-v2`, Apache-2.0, CPU, `docchat/rerank.py`; run the
eval with `--rerank`). Reading it honestly: reranking raised MRR (0.350 to 0.380)
and recall@3/@5, but recall@1 did not move and recall@10 only matches BM25. With
31 questions, a difference of one or two questions is noise. The set is small
and author-labelled; it is not a general benchmark. Answer-level numbers for the
offline composer are measured separately, below.

## Persistent vector store and HNSW index

`docchat/vectorstore.py` stores vectors and chunk text in SQLite (WAL) and
searches them with either an exact numpy backend or a FAISS HNSW index
(`pip install -r requirements-index.txt`). SQLite is the source of truth and the
index is rebuilt on open. Tested: restart reload, duplicate keys, per-document
delete, validation, atomic failed adds, tie order, and HNSW agreeing with exact.
It is a standalone component; the web UI and API still use the JSON cache and
in-memory search. Wiring them to the store is not done.

### Vector store wired into the library (Day 18)

That wiring is now done. Each store directory gains `vectors.sqlite3`: every
embedded chunk is written there with its page and character offsets as JSON
metadata (a new `meta` column, migrated for older stores). `Library.index()`
loads vectors from the shared store instead of re-reading every per-document
JSON cache, and pre-store libraries are migrated on first open from the
vectors already in their caches, without an embedder. The JSON caches stay:
they remain the provenance record, are fully validated on every open, and
only documents with valid provenance are queryable (store rows without a
cache are excluded; `remove` deletes both). A removed-then-re-added document
is restored to the store from its cached vectors without re-embedding.
Search itself is unchanged: the in-memory index still does dense/BM25/hybrid;
the store's own HNSW backend remains an evaluated component, not the query
path.

Measured by `eval/vectorstore_eval.py` (`eval/vectorstore-results.json`): 29
public arXiv papers, 10,155 chunks, 384 dimensions, 300 queries, 2 CPU cores.

| | exact (numpy) | HNSW (FAISS, M=32, efSearch=64) |
|---|---|---|
| median query | 0.99 ms | 0.20 ms |
| p95 query | 1.06 ms | 0.26 ms |
| load into memory | 0.15 s | 1.43 s |
| recall@10 vs exact | 1.0 (reference) | 0.9993 |

Caveats: the 300 queries are corpus passages, so each one's own chunk is in the
index; this measures only the approximation, not answer quality. Exact search
is already about 1 ms at this size, so HNSW saves little here; its advantage
would matter at much larger sizes, which were not tested. HNSW rebuilds the
graph on every open (about 1.2 s here) and every add or delete.

## Grounded generation with a quote check (extractive offline, model optional)

`docchat/generate.py` is verifier-first: whatever produces the claims, code
checks every quote against the cited passage and keeps only verified claims;
invented, altered, short or mis-sourced quotes are dropped, and an empty claim
list is an abstention. Two composers plug into that check:

- Extractive (default, no model): `extractive()` ranks passage sentences by
  content-word overlap with the question (same tokenizer as the BM25 ranker)
  and emits claims whose text IS the quote, so every answer sentence is a
  verbatim source sentence. No paraphrase means no hallucination surface; the
  remaining risk is a verbatim sentence that does not actually answer the
  question. `python -m docchat.generate PDF "question"` runs retrieval
  (hybrid) plus the extractive composer; the output names the composer used.
- Ollama (optional): `--model NAME` sends numbered passages to a local chat
  model (loopback endpoints only, bounded response), which must return JSON
  claims each carrying a quote and a passage number.

Tested with scripted model outputs, a fake local HTTP server, and the
extractive composer end to end on the real MiniLM index and sample PDF (26
tests): verification rules, malformed output, client request shape, size cap,
loopback refusal, retrieval-to-prompt wiring, verbatim-pick, abstention and
composer validation. **No real language model has been run through the Ollama
path here (no Ollama in the build environment), so model answer quality and
faithfulness rates are unmeasured.** A verified quote proves the words exist
in the passage, not that the claim follows from them; on the extractive path
the claim text is the quote, so that gap does not apply there.

### Composed answers in the library API, UI and CLI (Day 20)

The extractive composer is now wired into the library surfaces as an opt-in, so
the same cited passages can come back as a short quoted answer:

- `Library.ask(..., compose=True, max_claims=3)` adds a `composed` block:
  `{composer: 'extractive', status, claims: [{text, quote, passage, page,
  source_sha256}], warning}`. Each claim is a verbatim sentence copied from one
  citation and carries that citation's page and document hash. Only passages
  that already passed the abstention gate are candidates, so composing can never
  widen what counts as evidence, and an empty claim list means the gate or the
  question found nothing. `composed` is present whenever `compose=True`, even
  when the gate abstained, so a client has one shape to read.
- FastAPI: `POST /ask` takes `compose` (bool, default false) and `max_claims`
  (1-10, default 3); the stdlib UI's `POST /library/ask` takes
  `compose=true|false` and `max_claims` and rejects anything else with a 400.
- Browser UI: a *compose* checkbox under the retrieval controls renders the
  claims as a numbered list with page and document prefix, plus the warning
  that a quoted sentence can still miss the question.
- CLI: `python -m docchat.library ask STORE "question" --compose [--max-claims N]`.

Composition runs offline with no model and no extra dependency.

### Measuring the composed answer (Days 21-22)

`eval/answer_eval.py` asks the next question after the retrieval study: once the
composer turns passages into an answer, is the labelled evidence still there?
Same four-paper corpus and the same 46 author-labelled questions as the gate
study, hybrid retrieval, chunk 300/50, 0.34 cosine gate then compose (the
shipped order).

| run | evidence in retrieved passages | evidence in the answer | answerable with no answer | unanswerable abstained |
| --- | --- | --- | --- | --- |
| k=3, no rerank (default path) | 13/31 | 12/31 | 0/31 | 13/15 |
| k=5, no rerank | 15/31 | 12/31 | 0/31 | 13/15 |
| k=3, reranked | 16/31 | 15/31 | 0/31 | 13/15 |
| k=3, reranked, before the Day-22 splitter fix | 16/31 | 11/31 | 0/31 | 13/15 |
| raw composer, no gate (Day 21) | 13/31 | 11/31 | 0/31 | 2/15 |

Read it honestly. Retrieval is the first bottleneck: the labelled evidence is in
the top-3 passages only 13 times in 31 questions, and reranking lifts that to 16.
The composer then keeps most of what it is handed (15 of 16 when reranked, 12 of
13 by default), and it has almost no abstention ability of its own: all of the
abstention in the shipped path is the cosine gate's work, which is why the app
gates first and composes second. Raising k alone does not help the answer: more
passages mean more candidate sentences, and the extra ones are not better.
The Day-22 fix (sentence boundaries) is why the reranked row moved from 11 to 15:
the splitter used to end a sentence at the decimal point, so the sentence
carrying `Pdrop = 0.1`, `93.2` or `28.4 BLEU` was cut in half and could never
quote the evidence. One question is noise on 31; five is not.

Numbers are in `eval/answer-results.json` (default path),
`eval/answer-rerank-results.json` (reranked) and `eval/answer-results-nogate.json`
(no gate), all reproducible with
`python eval/answer_eval.py --download /tmp/corpus [--rerank] [--k N]`.

### Sentence-aware chunking (Day 24)

`docchat/pdf.py` has a second chunker, `chunk_pages_sentences(pages, target=300,
overlap_sentences=1, hard_max=500)`: it packs whole sentences up to a target
instead of cutting a fixed character window, so a chunk never splits a sentence
or a decimal, and offsets still refer to the exact page text. `eval/answer_eval.py
--chunker sentences` measures it on the same corpus and questions.

| chunker | chunks | evidence in retrieved passages | evidence in the answer |
| --- | --- | --- | --- |
| characters 300/50 (default) | 1156 | 13/31 | 12/31 |
| characters 300/50 + rerank | 1156 | 16/31 | 15/31 |
| sentences target 200 | 2200 | 11/31 | 11/31 |
| sentences target 300 | 1238 | 14/31 | 12/31 |
| sentences target 400 | 863 | 16/31 | 12/31 |
| sentences target 400 + rerank | 863 | 21/31 | 15/31 |

Sentence chunks at 400 find five more evidence passages than character chunks
once reranked (21 against 16) with a quarter fewer chunks, and the answer rate is
unchanged at 15/31, which says the composer is the limit again at that point.

The switch is done (Day 25): `chunk_document()` is now the one chunker the app
uses, for the library, the single-PDF path and the search CLI, at a 400-character
target and a 400-character hard cap because 500 is refused by the embedding model
on dense text. `CACHE_VERSION` went to 2, so a store written by the old chunking
rebuilds its chunks on the next add instead of trusting them, and there is a test
for exactly that. Existing stores pay one re-embed on first open after the
upgrade; that is the honest cost of changing how documents are cut.

### Answer selection: three ideas, one question of difference (Day 26)

With sentence chunks and rerank, retrieval hands the composer 21 of 31 labelled
evidence passages and the composer quoted 15. `eval/selection_eval.py` tests
whether that gap is a scoring problem, over the same retrieved passages:

| selection strategy | evidence in the answer |
| --- | --- |
| lexical overlap / sqrt(length) (previous default) | 15/31 |
| plus a small bonus for better-ranked passages (shipped) | 16/31 |
| plus rarity weighting of query terms | 16/31 |
| candidate sentences scored by the cross-encoder | 16/31 |

A fifth idea, letting a claim span two adjacent sentences, also scored 16/31, and
quoting the retrieved passages themselves (what the app already shows as the
excerpt) scores 20/31, exactly the retrieval number. That makes 20 the ceiling for
this composer and 16 its limit: five ways of choosing sentences all land on the
same number, so the remaining gap is the price of quoting one sentence instead of
a passage, not a tuning problem. `docs/day-27` has the full table.

All four of the sentence-level strategies land within one question, which is noise
on 31 questions. So selection
scoring is not the bottleneck: the remaining misses are answers whose number sits
in a neighbouring sentence or a table row, and reordering the candidates the
composer already has cannot reach them. The passage-rank bonus is shipped anyway
because it costs nothing and uses the ranking the retriever already computed
instead of ignoring it, and because ties between two equally good sentences
should go to the better-ranked passage. Numbers in
`eval/answer-selection-results.json`; reproducible with
`python eval/selection_eval.py --download /tmp/corpus`.

### Rerank is the default in the app, and it costs 0.4 s (Day 23)

Because the reranked row is three evidence hits better, the three app surfaces
now rerank by default: the library CLI (turn it off with `--no-rerank`), the
browser UI (checkbox on, labelled with the cost) and `POST /ask` in the FastAPI
app (`"rerank": false` to turn it off). The Python API `Library.ask` keeps
`rerank=False` as its default, because a library call should not quietly load a
second model.

Measured on the same 1156-chunk corpus, 46 questions, k=3, hybrid:

| step | mean | p50 | p95 |
| --- | --- | --- | --- |
| retrieval only | 24 ms | 21 ms | 34 ms |
| with cross-encoder rerank | 396 ms | 382 ms | 554 ms |

So reranking adds about 0.37 s per question here, a 16x increase on the retrieval
step and still under half a second, which is why it is the default in an
interactive app and not in a batch job. Loading the cross-encoder model costs
2.3 s once per process when it is already cached, and a one-time model download
the first time it is ever used.

## Tool-calling agent loop (hand-written, no framework)

`docchat/agent.py`: each step a local model returns one JSON action
(`search_documents`, `read_page`, `finish`). Code validates it, runs the tool and
feeds the result back. Limits: at most 6 steps (configurable 1 to 20), two
invalid outputs tolerated, repeated identical calls not re-run, unknown tools
refused. `finish` claims go through the same verbatim-quote check as
`docchat/generate.py`, against only passages the tools returned, and every step
is recorded in a trace. `python -m docchat.agent PDF "question" --model NAME`.

Tested with scripted model outputs (14 tests) and one test over the real MiniLM
index and sample PDF (runs when `DOCCHAT_MODEL_CACHE` is set; skipped
otherwise). **No real language model has driven it**, so tool-choice quality and
answer faithfulness are unmeasured. This is a plain loop, not LangChain,
LangGraph or LlamaIndex, and it has no memory across questions, planning or
multiple agents. Not wired into the web UI/API.

## Verification

```sh
python -m unittest discover -s tests -v
# equivalently, after installation: make test
# After a first model download, the release acceptance check is offline:
python eval/release_check.py --cache-dir .cache/fastembed
```

The full suite has **257 tests** (three need cached models and are skipped unless `DOCCHAT_MODEL_CACHE` is set), including real PDF extraction/rendering,
HTTP/ASGI validation, malformed-cache handling, citation binding, and an actual
English receipt OCR test when Tesseract is installed. Most retrieval/HTTP
unit tests use stub embeddings; they do not establish model accuracy. CI
example in `docs/ci/tests.yml.example` installs the English OCR engine and runs the suite; it is a template, not an active workflow or a claim of a remote CI pass.

`eval/release-results.json` records a separate real OCR + CPU embedding
acceptance check through the API: text PDF and scan upload, receipt total/page/
hash citation, policy citation after restart, absent-question abstention,
invalid-upload rejection, cache reuse and OCR metadata. The five earlier
`eval/*_check.py` checks remain regression tests with their saved results.
Only two synthetic PDFs are used. The earlier 6/6 page hits and 2/2 abstentions
are fixture results, not general accuracy, calibrated confidence or load tests.

Browser UI checks use real Chrome at desktop and phone widths, including
OCR upload, cited answer, insufficient evidence, error handling and inert
rendering of HTML-like document text. The UI uses text nodes, never document
HTML. Evidence images and notes: `docs/release.md`.

## Limits and safety

- Trusted local files only. Byte/page/character/pixel limits are guardrails,
  **not a hostile-PDF sandbox**. Native parsing can consume resources before
  checks. Do not expose either server or Ollama to the network.
- Loopback defaults and CLI bind checks do not replace authentication or
  browser-origin protections. An imported ASGI app can be served elsewhere
  by its caller; do not do this without separate hardening.
- PDF cap 20MiB, 100 pages, one million combined characters; merged library
  cap 5000 chunks. English MiniLM input is limited to 256 tokens with an
  explicit rejection instead of silent truncation. Linear vector search.
- OCR is opt-in on textless pages only, maximum 10 pages per PDF, 150DPI,
  bounded render pixels, 30-second Tesseract timeout per page. Printed English
  only tested. Blank pages may be OCR-attempted; no-text is not scan detection.
  Mixed pages with some text and unrecognized images are not OCR-augmented.
  Handwriting, tables, columns, rotations and tiny print may be wrong.
- Default evidence threshold 0.34 is tuned to the tiny synthetic fixture,
  not transferable or calibrated. Similarity is not a probability. New
  corpora need their own evaluation and threshold selection.
- Single-process, single-user library only. A process-local lock does not
  protect multiple CLI/server writers. Do not share a store between writers.
- Pinned Starlette 1.7.0 warns that httpx TestClient is deprecated in favor of
  httpx2. Tests pass on the pinned environment; migration is not claimed.
- No generative PDF answers, multi-turn memory or laptop GPU benchmarks.
  The optional image CLI `python -m docchat samples/receipt.png 'What is the
  total?'` requires a separately installed, running local Ollama model and
  has not had real-model inference verified here.

## License and references

Project code: MIT. Dependencies, engines and model licenses are separate;
no weights, Tesseract binary or language data are redistributed here.

- Tesseract manual / Apache-2.0: https://tesseract-ocr.github.io/tessdoc/
- Tesseract license: https://raw.githubusercontent.com/tesseract-ocr/tesseract/main/LICENSE
- MiniLM ONNX artifact: https://huggingface.co/Qdrant/all-MiniLM-L6-v2-onnx
- Ollama API: https://docs.ollama.com/api/chat
- Optional Qwen 7B artifact: https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct

The optional Qwen 7B metadata lists Apache-2.0, while the 3B variant has a
research/noncommercial license. Do not substitute variants for business use
without checking the exact artifact. Download size is not VRAM/RAM use.
Development history and interview questions are in `docs/day-*.md`. Those
notes describe their original session, not the current release contract.

This bounded PDF/scan release ends the planned feature work. Future projects
are separate; missing production and generative capabilities are limitations,
not an unending feature queue.
