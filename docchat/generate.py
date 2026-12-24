"""Grounded answer generation with a verbatim-quote check.

Two composers, one verifier. The Ollama path sends numbered passages to a local
chat model, which must return JSON claims, each with a quote copied from one
passage. The offline extractive path needs no model: it ranks passage sentences
by content-word overlap with the question and emits claims whose text IS the
quote. Both go through the same check: every quote must appear verbatim in its
cited passage, and only verified claims survive. This catches invented or
altered quotes. It does NOT prove a verified quote supports the claim written
next to it (on the model path), and it cannot detect a wrong claim that cites a
real but irrelevant quote. On the extractive path the claim text is the quote,
so that gap does not apply; the risk there is a verbatim sentence that does not
actually answer the question.
"""
import ipaddress
import json
import math
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

from .hybrid import tokenize

MIN_QUOTE_WORDS = 4
MAX_RESPONSE_BYTES = 256 * 1024
MAX_SENTENCE_WORDS = 60
SYSTEM = ('Answer only from the numbered passages. Reply with JSON only: '
          '{"claims":[{"text":"one sentence","source":N,"quote":"exact words copied from passage N"}]}. '
          'If the passages do not answer the question reply {"claims":[]}. Never use outside knowledge.')


def build_messages(question, passages):
    if not isinstance(question, str) or not question.strip():
        raise ValueError('question must not be blank')
    if not passages:
        raise ValueError('at least one passage is required')
    body = '\n\n'.join('[%d] %s' % (i, p) for i, p in enumerate(passages, 1))
    return [{'role': 'system', 'content': SYSTEM},
            {'role': 'user', 'content': 'Passages:\n%s\n\nQuestion: %s' % (body, question.strip())}]


class OllamaChat:
    """Local Ollama /api/chat client. Loopback endpoints only, bounded response."""

    def __init__(self, model, endpoint='http://127.0.0.1:11434', timeout=120):
        parsed = urllib.parse.urlparse(endpoint)
        host = parsed.hostname or ''
        try:
            loopback = host == 'localhost' or ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = False
        if parsed.scheme != 'http' or not loopback:
            raise ValueError('endpoint must be an http loopback address; documents stay on this machine')
        self.model, self.url, self.timeout = model, endpoint.rstrip('/') + '/api/chat', timeout

    def __call__(self, messages):
        payload = json.dumps({'model': self.model, 'messages': messages, 'stream': False,
                              'format': 'json', 'options': {'temperature': 0}}).encode()
        req = urllib.request.Request(self.url, payload, {'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                raw = r.read(MAX_RESPONSE_BYTES + 1)
        except (urllib.error.URLError, OSError) as exc:
            raise RuntimeError('could not reach the local model server') from exc
        if len(raw) > MAX_RESPONSE_BYTES:
            raise RuntimeError('model response too large')
        try:
            return json.loads(raw)['message']['content']
        except (ValueError, KeyError, TypeError) as exc:
            raise RuntimeError('unexpected model server response') from exc


def norm(text):
    return re.sub(r'\s+', ' ', text).strip().lower()


@dataclass
class Grounded:
    status: str  # answered | abstained | rejected
    claims: list = field(default_factory=list)  # verified: text, source, quote
    dropped: list = field(default_factory=list)  # (reason, claim) that failed checks
    warning: str = ('Quotes are verified verbatim against the cited passage. That does not prove '
                    'the claim follows from the quote. Check the original.')

    @property
    def answer(self):
        return ' '.join(c['text'] for c in self.claims)


def verify(raw, passages):
    """Parse model output and keep only claims whose quote appears in the cited passage."""
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return Grounded('rejected', dropped=[('output was not valid JSON', None)])
    claims = data.get('claims') if isinstance(data, dict) else None
    if not isinstance(claims, list):
        return Grounded('rejected', dropped=[('JSON had no claims list', None)])
    if not claims:
        return Grounded('abstained')
    kept, dropped = [], []
    haystacks = [norm(p) for p in passages]
    for c in claims[:10]:
        if not isinstance(c, dict):
            dropped.append(('claim was not an object', None))
            continue
        text, src, quote = c.get('text'), c.get('source'), c.get('quote')
        if not isinstance(text, str) or not text.strip() or not isinstance(quote, str):
            dropped.append(('missing text or quote', c))
        elif type(src) is not int or not 1 <= src <= len(passages):
            dropped.append(('source is not a passage number', c))
        elif len(quote.split()) < MIN_QUOTE_WORDS:
            dropped.append(('quote too short to count as evidence', c))
        elif norm(quote) not in haystacks[src - 1]:
            dropped.append(('quote not found verbatim in cited passage', c))
        else:
            kept.append({'text': text.strip(), 'source': src, 'quote': quote.strip()})
    return Grounded('answered' if kept else 'rejected', kept, dropped)


def answer(question, passages, generator):
    """generator(messages) -> str. Returns a Grounded result; never raises on bad model output."""
    return verify(generator(build_messages(question, passages)), passages)


def _sentences(text):
    """Sentence spans of a passage; the whole passage if it has no boundary.

    A boundary is '.', '!' or '?' followed by whitespace or the end of the text.
    Requiring that trailing whitespace is what keeps "0.1", "3.14" and "e.g." in
    one piece: splitting there used to truncate the very number an answer needed
    ("dropout rate Pdrop = 0." instead of "Pdrop = 0.1").
    """
    out, start = [], 0
    for i, ch in enumerate(text):
        if ch not in '.!?':
            continue
        following = text[i + 1] if i + 1 < len(text) else ''
        if following and not following.isspace():
            continue
        out.append(text[start:i + 1])
        start = i + 1
    tail = text[start:]
    if tail:
        out.append(tail)
    spans = [s.strip() for s in out if s.strip()]
    return spans if spans else [text]


def extractive(question, passages, *, max_claims=3):
    """Grounded answer without a model: claims are verbatim sentences.

    Ranks each sentence by its content-word overlap with the question (the
    same tokenizer and stop list as the BM25 ranker), keeps the best few, and
    emits claims whose text IS the quote. The claims go through the same
    verify() check as model output, so the composer can only return sentences
    that appear verbatim in a retrieved passage. No paraphrase means no
    hallucination surface; the cost is that answers read as quoted sentences,
    not prose. Returns Grounded('abstained') when the question has no content
    words or no sentence shares one.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError('question must not be blank')
    if not passages:
        raise ValueError('at least one passage is required')
    if type(max_claims) is not int or not 1 <= max_claims <= 10:
        raise ValueError('max_claims must be 1-10')
    qterms = set(tokenize(question))
    if not qterms:
        return Grounded('abstained')
    scored = []
    for pi, passage in enumerate(passages):
        # Passages arrive best-ranked first, so a sentence from an earlier passage
        # wins a tie. The bonus is small (1.0, 0.87, 0.77, ...): it breaks ties
        # using the ranking the retriever already computed, and a clearly better
        # sentence further down still wins. Measured effect: one question in 31,
        # which is noise (see eval/selection_eval.py).
        rank_bonus = 1.0 / (1.0 + 0.15 * pi)
        for si, sentence in enumerate(_sentences(passage)):
            words = sentence.split()
            if not MIN_QUOTE_WORDS <= len(words) <= MAX_SENTENCE_WORDS:
                continue
            overlap = len(qterms & set(tokenize(sentence)))
            if overlap:
                score = overlap / math.sqrt(len(words)) * rank_bonus
                scored.append((-score, pi, si, sentence.strip()))
    scored.sort()
    claims = [{'text': s, 'source': pi + 1, 'quote': s}
              for _, pi, _, s in scored[:max_claims]]
    return verify(json.dumps({'claims': claims}), passages)


def rag_extractive(index, question, *, k=4, method='hybrid', max_claims=3):
    """Retrieve k passages from an Index and compose offline. Returns (Grounded, matches)."""
    matches = index.search(question, k=k, method=method)
    if not matches:
        return Grounded('abstained'), []
    return extractive(question, [m.text for m in matches], max_claims=max_claims), matches


def rag_answer(index, question, generator, *, k=4, method='hybrid'):
    """Retrieve k passages from an Index, generate, verify. Returns (Grounded, matches)."""
    matches = index.search(question, k=k, method=method)
    if not matches:
        return Grounded('abstained'), []
    return answer(question, [m.text for m in matches], generator), matches


def main():
    import argparse
    from .pdf import chunk_pages, read_pdf
    from .search import Index, LocalEmbedder
    ap = argparse.ArgumentParser(description='Answer from a PDF; quotes are verified verbatim. '
                                 'Default composer is offline and extractive (no model needed); '
                                 '--model switches to a local Ollama chat model.')
    ap.add_argument('pdf')
    ap.add_argument('question')
    ap.add_argument('--model', help='an Ollama model you have pulled, e.g. llama3.2; omit for the offline extractive composer')
    ap.add_argument('--endpoint', default='http://127.0.0.1:11434')
    ap.add_argument('--k', type=int, default=4)
    a = ap.parse_args()
    index = Index(chunk_pages(read_pdf(a.pdf), size=300, overlap=50), LocalEmbedder())
    if a.model:
        result, matches = rag_answer(index, a.question, OllamaChat(a.model, a.endpoint), k=a.k)
        composer = 'ollama:' + a.model
    else:
        result, matches = rag_extractive(index, a.question, k=a.k)
        composer = 'extractive'
    print(json.dumps({'status': result.status, 'answer': result.answer, 'claims': result.claims,
                      'dropped': len(result.dropped), 'warning': result.warning, 'composer': composer,
                      'pages': [m.page for m in matches]}, indent=2))


if __name__ == '__main__':
    main()
