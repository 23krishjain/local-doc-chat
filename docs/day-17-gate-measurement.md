# Day 17: measuring the abstention gate (and what the data actually said)

Question: can the dense-cosine evidence gate be re-tuned for bm25/hybrid, as
the Day 15 caveat suggested?

Method: `eval/gate_eval.py` runs 31 answerable questions
(`eval/hybrid_cases.json`) plus 15 new author-written unanswerable questions
(`eval/gate_unanswerable.json`, everyday topics absent from the corpus) over
the same four-arXiv-paper corpus as the retrieval eval, and records the top-1
dense cosine per mode and the top-1 cross-encoder score for hybrid+rerank.
Results committed at `eval/gate-results.json`.

What the data said
- At the current 0.34 default, every mode produces wrong answers on this
  corpus: dense 28/46, bm25 20/46, hybrid 26/46, hybrid+rerank 25/46. The
  unanswerable questions get top-1 cosines well above 0.34.
- No dense-cosine threshold separates the two classes here: the best dense
  threshold still answered 16 irrelevant passages. So the Day 15 plan of
  "re-tune the number" is measurably wrong for this corpus; the signal itself
  is too weak. The 0.34 default stays, with the caveat now quantified.
- The cross-encoder score separates better but not cleanly: the conservative
  point with zero wrong answers (8.0) answers only 1 of the 7 answerable
  questions whose top-1 was relevant. It trades almost all recall for safety.

What shipped
- `Library.ask(..., gate='cosine'|'ce', ce_min_score=8.0)`. `gate='ce'` needs
  `rerank=True`; it scores the top passage with the cross-encoder and abstains
  below `ce_min_score`, bypassing the cosine gate (which cannot help here).
  Responses carry `gate`, `ce_score` and `ce_min_score`. Wired through the
  CLI (`--gate`, `--ce-min-score`), the JSON API (`gate`, `ce_min_score`
  fields) and the stdlib web endpoint (`gate`, `ce_min_score` params), all
  with strict validation. Defaults are unchanged: cosine gate at 0.34.
- 6 new tests (CE abstain/answer/fields, option validation, web/API 400s).

Honest reading: the CE gate is a measured safety-first option, not a fix.
On this corpus it abstains on most answerable questions. A gate that actually
separates needs a different signal or a larger, less author-labelled corpus.
