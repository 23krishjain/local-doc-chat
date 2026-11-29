"""A small hand-written tool-calling loop over retrieval, with limits and a trace.

Each step the model returns one JSON action. Code validates it, runs the tool,
and feeds the result back. The loop stops on `finish`, on the step limit, or on
repeated invalid output. The final answer is checked with the same verbatim-quote
rule as docchat.generate, against only the passages the tools actually returned.
No agent framework is used.
"""
import json

from .generate import Grounded, norm, verify

MAX_STEPS = 6
MAX_INVALID = 2
MAX_TOOL_CHARS = 2000
SYSTEM = ('You answer questions about documents using tools. Reply with ONE JSON object per turn: '
          '{"tool":"search_documents","args":{"query":"..."}} or {"tool":"read_page","args":{"passage":N}} '
          'or {"tool":"finish","args":{"claims":[{"text":"...","source":N,"quote":"exact words from passage N"}]}}. '
          'Passages are numbered as results arrive. Use finish with an empty claims list if the documents do not answer. '
          'Never use outside knowledge.')


class Agent:
    """search: callable(query) -> list of (page, text). generator: callable(messages) -> str."""

    def __init__(self, search, generator, *, max_steps=MAX_STEPS):
        if type(max_steps) is not int or not 1 <= max_steps <= 20:
            raise ValueError('max_steps must be 1-20')
        self.search, self.generator, self.max_steps = search, generator, max_steps

    def run(self, question):
        if not isinstance(question, str) or not question.strip():
            raise ValueError('question must not be blank')
        messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': question.strip()}]
        passages, pages, trace, invalid, seen = [], [], [], 0, set()
        for step in range(1, self.max_steps + 1):
            raw = self.generator(messages)
            messages.append({'role': 'assistant', 'content': raw if isinstance(raw, str) else ''})
            action, error = parse_action(raw)
            if error:
                invalid += 1
                trace.append({'step': step, 'error': error})
                if invalid > MAX_INVALID:
                    return self._result('rejected', Grounded('rejected', dropped=[('too many invalid actions', None)]), trace, pages)
                messages.append({'role': 'user', 'content': 'Invalid action: %s. Reply with one valid JSON action.' % error})
                continue
            tool, args = action['tool'], action['args']
            if tool == 'finish':
                trace.append({'step': step, 'tool': 'finish'})
                if not passages:
                    return self._result('abstained', Grounded('abstained'), trace, pages)
                return self._result(None, verify(json.dumps({'claims': args.get('claims', [])}), passages), trace, pages)
            key = (tool, json.dumps(args, sort_keys=True))
            if key in seen:
                out = 'Repeated call. Use a different query or finish.'
            elif tool == 'search_documents':
                q = args.get('query')
                if not isinstance(q, str) or not q.strip():
                    out = 'search_documents needs a non-empty query string.'
                else:
                    hits = self.search(q.strip())[:4]
                    lines = []
                    for page, text in hits:
                        passages.append(text)
                        pages.append(page)
                        lines.append('[%d] (page %d) %s' % (len(passages), page, text[:MAX_TOOL_CHARS]))
                    out = '\n'.join(lines) or 'No results.'
            elif tool == 'read_page':
                n = args.get('passage')
                out = ('[%d] %s' % (n, passages[n - 1][:MAX_TOOL_CHARS]) if type(n) is int and 1 <= n <= len(passages)
                       else 'passage must be a number already returned by a search.')
            else:
                out = 'Unknown tool.'
            seen.add(key)
            trace.append({'step': step, 'tool': tool, 'args': args, 'result_chars': len(out)})
            messages.append({'role': 'user', 'content': out})
        return self._result('step_limit', Grounded('abstained'), trace, pages)

    @staticmethod
    def _result(forced, grounded, trace, pages):
        return {'status': forced or grounded.status, 'answer': grounded.answer, 'claims': grounded.claims,
                'dropped': len(grounded.dropped), 'steps': len(trace), 'trace': trace,
                'passage_pages': pages, 'warning': grounded.warning}


def parse_action(raw):
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return None, 'output was not valid JSON'
    if not isinstance(data, dict) or not isinstance(data.get('tool'), str):
        return None, 'missing tool name'
    args = data.get('args', {})
    if not isinstance(args, dict):
        return None, 'args must be an object'
    if data['tool'] not in ('search_documents', 'read_page', 'finish'):
        return None, 'unknown tool'
    return {'tool': data['tool'], 'args': args}, None


def index_search(index, k=4, method='hybrid'):
    """Adapt a docchat Index to the Agent's search callable."""
    return lambda query: [(m.page, m.text) for m in index.search(query, k=k, method=method)]


def main():
    import argparse
    from .generate import OllamaChat
    from .pdf import chunk_pages, read_pdf
    from .search import Index, LocalEmbedder
    ap = argparse.ArgumentParser(description='Tool-calling document agent over a local Ollama model.')
    ap.add_argument('pdf')
    ap.add_argument('question')
    ap.add_argument('--model', required=True)
    ap.add_argument('--endpoint', default='http://127.0.0.1:11434')
    ap.add_argument('--max-steps', type=int, default=MAX_STEPS)
    a = ap.parse_args()
    index = Index(chunk_pages(read_pdf(a.pdf), size=300, overlap=50), LocalEmbedder())
    print(json.dumps(Agent(index_search(index), OllamaChat(a.model, a.endpoint), max_steps=a.max_steps).run(a.question), indent=2))


if __name__ == '__main__':
    main()
