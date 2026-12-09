# Day 19: offline extractive composer for grounded generation

Problem: the grounded-generation pipeline (Day 13) only ran with an Ollama
model, and there is no Ollama in this environment, so `docchat.generate` had
never answered a real question end to end. The pipeline is verifier-first, so
the model is a pluggable claim source. That means an offline composer can run
through the same verification today.

What changed
- `docchat.generate.extractive(question, passages, max_claims=3)`: splits
  passages into sentences, scores each by content-word overlap with the
  question (same tokenizer and stop list as the BM25 ranker), keeps the best
  few, and emits claims whose text IS the quote. The claims go through the
  same `verify()` as model output, so the composer can only ever return
  sentences that appear verbatim in a retrieved passage.
- `rag_extractive(index, question, k=4, method='hybrid')`: retrieval plus
  composition in one call, mirroring `rag_answer`.
- CLI: `--model` is now optional. Without it, `python -m docchat.generate PDF
  "question"` uses the extractive composer and the output names the composer
  used. The Ollama path is unchanged.
- 9 new tests (227 total): verbatim-pick, text-equals-quote invariant,
  abstention on no-overlap and stopword-only questions, claim cap, short
  sentences excluded, punctuation-free passages, validation, and an
  end-to-end index round trip.

Trade-offs, stated plainly
- No paraphrase means no hallucination surface on this path: every answer
  sentence is a verbatim source sentence with its page. The cost is that
  answers read as quoted sentences, not prose, and a multi-passage answer is
  a stitch of quotes.
- The remaining failure mode is relevance, not fidelity: a verbatim sentence
  can be top-overlap yet not actually answer the question. Lexical overlap is
  a weak answer-ness signal; that is what the measured abstention gate is
  for, and the two compose.

Interview questions this prepares
- Why route the offline composer through the same verifier? One validation
  path means the safety invariant (claims quote the cited passage verbatim)
  holds regardless of which composer produced them, and tests pin it for both.
- Why not just wait for a real model? Verification-first design: the value of
  the pipeline is the check, not the model. An extractive baseline makes the
  whole loop runnable and testable offline, and gives the future model path a
  floor to beat.

Not done: a real LLM run through the Ollama path, wiring generation into the
API/UI (extractive or otherwise), answer-level evaluation of the composer.
