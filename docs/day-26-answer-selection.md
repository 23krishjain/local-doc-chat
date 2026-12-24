# Day 26: three selection ideas, one question of difference

Day 24 left a specific gap: retrieval hands the composer 21 of 31 labelled
evidence passages, and the composer quotes 15. The obvious next move is to
improve how it picks sentences. This slice tried three ways and measured them
against the same retrieved passages.

What was tried
`eval/selection_eval.py` runs four selection strategies over identical passages
(sentence chunks at 400, hybrid, k=3, rerank, 0.34 gate):

| strategy | evidence in the answer |
| --- | --- |
| lexical overlap / sqrt(sentence length) (previous default) | 15/31 |
| plus a small bonus for better-ranked passages (shipped) | 16/31 |
| plus rarity weighting of query terms across passages | 16/31 |
| candidate sentences scored by the cross-encoder itself | 16/31 |

What that means
- All four are within one question of each other, which is noise on 31 questions.
  The gap is not a scoring problem.
- Looking at the misses explains why: the answers sit in a neighbouring sentence
  or a table row. "BLEU score of 28.4" is one sentence in a table-heavy paper;
  "93.2" appears inside a results table. A composer that may only quote whole
  sentences from the retrieved passages cannot reach those by reordering what it
  already has.
- The sentence-level cross-encoder was the most expensive idea (a second scoring
  pass over every candidate sentence) and bought nothing, so it is not shipped.

What shipped
- The passage-rank bonus, 1 / (1 + 0.15 * rank), in `extractive()`. It is kept
  for two reasons that do not depend on the measurement: it uses the ranking the
  retriever already computed instead of throwing it away, and it makes ties
  between equally good sentences go to the better-ranked passage.
- `eval/selection_eval.py` and `eval/answer-selection-results.json`, so the
  negative result is recorded and nobody has to re-run it to find out.
- Two tests: a tie goes to the better-ranked passage, and a clearly better
  sentence further down still wins.
- Shipped-path numbers re-measured: 21/31 evidence retrieved, 16/31 in the answer
  (up from 15), unanswerable abstention unchanged at 13/15.

Why ship a change that is within noise
Because the alternative is worse on two counts: it ignores information the app
already has, and it leaves the next person to try the same four ideas. The
comment in the code says the effect is one question in 31 and points at the
eval, so nobody can mistake it for an improvement it is not.

Not done: no way to quote a table row or two adjacent sentences (that is the
actual next step, and it is a different feature, not a scoring tweak), no human
rating, and no larger corpus.
