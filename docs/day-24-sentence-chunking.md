# Day 24: sentence-aware chunking, measured

Problem: Day 22 established that retrieval is the bottleneck, and retrieval reads
fixed character windows that cut sentences in half. A half sentence is a bad
evidence chunk: it can end mid-number and it reads as noise to the embedder.

What was added
- `chunk_pages_sentences(pages, target=300, overlap_sentences=1, hard_max=500)`:
  packs whole sentences up to a target length, carries the last sentence as
  overlap, and splits only a sentence longer than `hard_max` at whitespace (the
  embedder refuses inputs over 256 tokens). Offsets still refer to the exact page
  text, so citations stay byte-bound, and pages are never merged.
- `eval/answer_eval.py --chunker sentences`, so the comparison is reproducible.
- 11 new tests (253 total): offsets slice back to the page text, no sentence is
  cut, decimals stay whole, no text lost without overlap, overlap repeats the last
  sentence, short page is one chunk, overlong sentence split at whitespace,
  no-text pages skipped, pages never merged, validation, and the character
  chunker still working.

Measured, same corpus and 46 questions, hybrid, k=3, gate then compose

| chunker | chunks | evidence in retrieval | evidence in answer |
| --- | --- | --- | --- |
| characters 300/50 (default) | 1156 | 13/31 | 12/31 |
| characters 300/50 + rerank | 1156 | 16/31 | 15/31 |
| sentences 200 | 2200 | 11/31 | 11/31 |
| sentences 300 | 1238 | 14/31 | 12/31 |
| sentences 400 | 863 | 16/31 | 12/31 |
| sentences 400 + rerank | 863 | 21/31 | 15/31 |

What it says
- Sentence chunks at 400 plus rerank find five more evidence passages than the
  current setup (21 against 16) with a quarter fewer chunks, which is a real
  retrieval win and cheaper to embed.
- The answer rate does not move (15/31). With more evidence retrieved, the
  composer becomes the limiter again: it quotes 15 of 21. That is the same
  selection weakness Day 21 identified, now with a better upstream.
- Smaller sentence chunks are worse, not better: 200-char sentence chunks give
  2200 chunks and 11/31 retrieval. Fragments without context embed badly.
- Target 500 is refused outright by the embedding model on dense text. So the
  library's current 500-character window is already at the edge, and a sentence
  chunker at that size is not safe without a token-aware cap.

Why the library default did not change tonight
Switching the library to sentence chunks means choosing a safe size (400 here, on
one corpus, with the model's token limit as the hard stop), bumping
`CACHE_VERSION` so stored chunks are rebuilt rather than silently reused, and
updating the library tests that assert the current chunk text. Half of that would
be worse than none: a default change with stale caches is a correctness bug. The
chunker and its measurement are in place; the switch is the next slice.

Not done: no token-aware size selection (characters are a proxy), no measurement
on a corpus with tables or multi-column layouts, and the answer-rate ceiling is
untouched.
