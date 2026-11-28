# Day 13: grounded generation with verbatim-quote verification

- `generate.py`: prompt builder, loopback-only OllamaChat client, `verify()`,
  `answer()`, `rag_answer()` (retrieval + generation) and a CLI.
- Rules: quote must appear in the cited passage after whitespace/case
  normalisation, at least 4 words, source must be a real passage number, at most
  10 claims. Failures are dropped and reported, never raised.
- 17 tests, no network beyond a loopback fake server.
- Not measured: any real model. No faithfulness or answer-quality numbers exist.
- Weak spot: quote verification cannot catch a real quote that does not support
  the claim.

Next: a tool-calling agent loop with step limits and traces; run it against a
real local model if one becomes available.
