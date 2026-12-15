# Day 21: measuring the composed answer

Problem: the README has said "answer quality unmeasured" since generation was
added. That was honest, and it was also a hole: the composer shipped without a
single number attached to it.

What was measured
`eval/answer_eval.py` runs the shipped composition path over the same four-paper
corpus and the same 46 author-labelled questions the gate study uses (31
answerable with a labelled evidence string, 15 unanswerable off-topic questions),
hybrid retrieval, k=3, chunk 300/50.

| run | evidence in retrieved passages | evidence in the answer | answerable with no answer | unanswerable abstained |
| --- | --- | --- | --- | --- |
| shipped path (0.34 cosine gate, then compose) | 13/31 | 11/31 | 0/31 | 13/15 |
| raw composer, no gate | 13/31 | 11/31 | 0/31 | 2/15 |

What the numbers say
- Composition loses evidence: 13 retrievable evidence hits become 11 quoted
  answers. Expected, since the composer selects sentences and can never add
  evidence; the check `evidence_in_answer <= evidence_in_retrieval` is asserted
  in the output as `monotonic`.
- The composer has almost no abstention ability of its own: without a gate it
  answered 13 of 15 questions about topics that are not in the corpus. It picks
  the best-overlapping sentence because that is all it does.
- Therefore all of the abstention in the shipped path is the cosine gate's work
  (13/15), and the gate lets every answerable question through (0/31 abstained).
  That is exactly the order the app already uses: gate, then compose.
- 11/31 is not a good answer rate. It is the honest consequence of retrieving
  the labelled evidence only 13 times in 31 questions with this chunking and
  this corpus. The bottleneck upstream is retrieval, not the composer.

Why this is still worth having
A number that makes the weak link obvious is worth more than a claim that the
pipeline is verified. This one points at retrieval and at the gate, not at the
composer, and it gives the next slice a target.

Caveats, stated in the output file itself
46 author-labelled questions over four papers; a difference of one or two
questions is noise; it measures whether the labelled evidence survives
composition, not whether the answer is good. A quoted sentence containing the
evidence can still be a poor answer to the question.

Not done: no human rating of answers, no comparison against the model composer
(there is still no real LLM run here), no larger or external dataset, and no
per-question analysis beyond the raw JSON.
