# Day 25: switching the library to sentence chunks

Day 24 added the sentence chunker and measured it, then left the app on the old
500-character window because a default change without cache invalidation is a
correctness bug. This slice finishes the switch.

What changed
- `chunk_document(pages, source=)` in `docchat/pdf.py` is now the single chunking
  entry point: sentence chunks, 400-character target, one sentence of overlap,
  400-character hard cap. 400 and not 500 because 500 is refused by the embedding
  model on dense text (measured on Day 24).
- The library, the single-PDF answer path and the search CLI all call it, so the
  app cuts documents one way instead of three.
- `CACHE_VERSION` 1 -> 2. A cache written by the old chunking fails the version
  check and is rebuilt on the next add, instead of being trusted and returning
  chunks that no longer match how the app cuts text.
- 2 new tests (255 total): a multi-sentence document produces several chunks, each
  ending on sentence punctuation, with the page offsets still slicing back to the
  exact page text and `Pdrop = 0.1` intact; and a cache file downgraded to the old
  version is recomputed rather than reused.

Why this is a correctness change, not only a quality one
The library trusts its cache when the cached chunks reproduce the freshly parsed
ones. Changing the chunker without changing the version would have left old
stores returning chunks cut by a rule the code no longer uses, and the mismatch
would only show up as odd answers. The version bump makes the rebuild explicit,
and the test pins it.

Cost
Existing stores re-embed their documents once on the first add after the upgrade.
On the sample PDF that is instant; on a large library it is the embedding time for
every document. That is the price of changing how documents are cut, and it is
worth stating rather than hiding.

Measured effect (Day 24 numbers, same corpus and questions, hybrid, k=3, gate
then compose): evidence retrieved 21/31 against 16/31 for the character window
once reranked, with a quarter fewer chunks; the composed answer rate stays 15/31
because selection is the next limit.

Not done: no token-aware size selection (characters remain a proxy, with 400 as
the measured safe cap), no re-chunking without a re-embed, and no measurement on
tables or multi-column PDFs.
