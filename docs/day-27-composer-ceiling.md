# Day 27: where the composed answer tops out

Yesterday's finding was that selection scoring does not matter (four strategies,
one question apart). The recorded next step was to let a claim span two adjacent
sentences, on the theory that the misses were numbers in the neighbouring
sentence. This slice tried it, and then measured the ceiling, and the answer is
that the sentence-quoting composer has reached its limit on this corpus.

What was tried
- Two-sentence claims: every sentence and every adjacent pair, scored the same
  way, with overlapping spans dropped so nothing is quoted twice. Implemented,
  run, measured: 16/31, exactly the same as single sentences. The misses are not
  adjacent-sentence problems.
- The ceiling: quote the retrieved passages themselves (what the app already
  shows as the excerpt) instead of composing from sentences. That scores 20/31,
  which is precisely the retrieval number: if the evidence was retrieved, quoting
  the passage always contains it.

Measured, same corpus, sentence chunks at 400, hybrid, k=3, rerank, 0.34 gate

| strategy | evidence in the answer |
| --- | --- |
| lexical overlap (before Day 26) | 15/31 |
| + passage-rank bonus (shipped) | 16/31 |
| + rarity weighting | 16/31 |
| + two adjacent sentences | 16/31 |
| candidate sentences scored by the cross-encoder | 16/31 |
| whole retrieved passages (the ceiling) | 20/31 |

What that means
- Sentence-level quoting tops out at 16/31 and five different ways of choosing
  sentences all land on the same number. That is the feature's limit here, not a
  tuning problem.
- The gap to the ceiling is four questions, and it is exactly the price of
  quoting one sentence instead of a passage: readability bought with coverage.
  A user can already get the passage view; the composed answer is the shorter
  reading.
- The two-sentence change is reverted. It made answers longer with no measured
  gain, and shipping it would have been a preference dressed up as an
  improvement.

What shipped
- `eval/selection_eval.py` now measures the pairs variant and the ceiling, so
  the whole picture is one command, and `eval/answer-selection-results.json`
  records it.
- No production code change. That is the honest outcome of the experiment: the
  next real step is not another selection tweak, it is either a model composer
  (which needs a real LLM run this environment does not have) or a table-aware
  extractor, and both are new features rather than tuning.

Not done: no table extraction, no model composer, no answer-quality rating, and
no corpus beyond these four papers and 46 author-labelled questions.
