# Day 14: tool-calling agent loop

- `agent.py`: JSON action protocol, three tools, step cap, invalid-output
  budget, repeat-call guard, per-step trace, final claims verified verbatim
  against retrieved passages only (a claim citing a passage never retrieved is
  dropped; finishing before any search abstains).
- 15 tests: 14 scripted-model, 1 real-retrieval (needs cached model).
- Not done: no real LLM run, no tool-selection or faithfulness metrics, no
  framework port, no UI/API wiring.

Next: port the same tools to LangChain or LlamaIndex only if it runs, to learn
what a framework adds; or wire retrieval options into the API. Durable-jobs is
still carried.
