# Day 22: the sentence splitter was cutting numbers in half

Day 21 left a number nobody liked: the composed answer quoted the labelled
evidence in 11 of 31 questions, and the note said the bottleneck was retrieval.
Half of that was right. This slice found the other half.

What was wrong
`_sentences()` ended a sentence at any `.`, so a decimal point split the text:

    "... we use a rate of Pdrop = 0.1."   ->   "... we use a rate of Pdrop = 0."

The composer could then never quote the evidence for that question (`Pdrop =
0.1`), and the same truncation hit `93.2` (BERT SQuAD F1), `28.4 BLEU` and
similar. The quote looked plausible, which is exactly the kind of wrong that a
verbatim check cannot catch: the words really are in the passage, they are just
not the whole number.

The fix
A boundary is now `.`, `!` or `?` followed by whitespace or the end of the text.
Requiring that trailing whitespace keeps `0.1`, `3.14` and `e.g.` in one piece.

What I tried and rejected
Also treating a newline as a sentence boundary. It looked right for headings, and
it measured much worse: 12 -> 5 evidence hits, because PDF extraction puts line
breaks in the middle of sentences, so the composer got a pile of fragments, many
under the four-word floor, and picked worse ones. Reverted, and the measurement
is the reason.

Measured, same corpus and questions as Day 21 (hybrid, chunk 300/50, 0.34 gate
then compose):

| run | evidence in retrieved passages | evidence in the answer |
| --- | --- | --- |
| k=3, no rerank (default path) | 13/31 | 12/31 |
| k=5, no rerank | 15/31 | 12/31 |
| k=3, reranked | 16/31 | 15/31 |
| k=3, reranked, before this fix | 16/31 | 11/31 |

Unanswerable abstention is unchanged at 13/15 in every row.

What the numbers say
- The splitter, not the selector, was the thing losing evidence once retrieval
  was good: the reranked path went from 11 to 15 without touching selection.
- Retrieval is still the first bottleneck: 13/31 in the default path. Reranking
  buys three more retrieved evidence hits and, with the fixed splitter, four more
  answered ones.
- More passages is not better: k=5 finds two more evidence hits than k=3 but the
  answer rate stays at 12, because the extra passages add candidate sentences
  without adding the right one to the top.
- Five questions is not noise on 31; one question is. The default-path change
  (11 -> 12) is noise; the reranked change (11 -> 15) is not.

What changed in the code
- `docchat/generate.py`: the boundary rule above, with a docstring that says why
  the whitespace requirement exists.
- `eval/answer_eval.py`: `--chunk`, `--overlap`, `--rerank` and `--rerank-depth`,
  so the grid above is reproducible; results in `eval/answer-results.json` and
  `eval/answer-rerank-results.json`.
- 3 new tests (242 total): decimals stay inside a sentence, abbreviations do not
  end one, and a newline does not split one.

Not done: no change to selection scoring (term weighting, passage priors) beyond
the splitter fix, no human rating, still no real LLM comparison, and the chunk
grid stops at 300 because 600 characters of arXiv text exceeds the embedder's
256-token limit.
