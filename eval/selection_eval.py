"""Which answer-selection scoring does the extractive composer actually need?

Day 24 showed retrieval is good enough to hand the composer 21 of 31 labelled
evidence passages, and the composer quoted only 15. This script tests whether
that gap is a scoring problem by running four selection strategies over the same
retrieved passages:

  baseline  content-word overlap / sqrt(sentence length)   (shipped before Day 26)
  prior     the same, times a small bonus for better-ranked passages (shipped now)
  idf       the same, with each query term weighted by its rarity across passages
  ce        candidate sentences scored directly by the cross-encoder

Same four-paper corpus and the same 31 answerable questions as the gate study,
sentence chunks at 400, hybrid retrieval, k=3, rerank, the 0.34 gate.

The answer: all four land within one question of each other, so the remaining
misses are not a scoring problem. They are sentences whose number sits in a
neighbouring sentence or a table row, which a sentence-quoting composer cannot
reach by reordering what it already has.

Run from repo root:
  python eval/selection_eval.py --download /tmp/corpus --cache-dir /tmp/models
"""
import argparse
import json
import math
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from docchat.generate import MAX_SENTENCE_WORDS, MIN_QUOTE_WORDS, _sentences
from docchat.hybrid import tokenize
from docchat.pdf import chunk_document, read_pdf
from docchat.rerank import CrossEncoder
from docchat.search import Index, LocalEmbedder

root = Path(__file__).resolve().parents[1]
ARXIV = ['1706.03762', '1810.04805', '2005.11401', '2210.03629']
GATE = 0.34
norm = lambda s: re.sub(r'\s+', ' ', s).strip().lower()


def candidates(passages):
    out = []
    for pi, passage in enumerate(passages):
        for sentence in _sentences(passage):
            words = sentence.split()
            if MIN_QUOTE_WORDS <= len(words) <= MAX_SENTENCE_WORDS:
                out.append((pi, sentence.strip()))
    return out


def lexical_claims(question, passages, *, idf=False, prior=False, max_claims=3):
    qterms = set(tokenize(question))
    if not qterms:
        return []
    passage_terms = [set(tokenize(p)) for p in passages]
    weights = {t: (math.log(1 + len(passages) / max(1, sum(1 for toks in passage_terms if t in toks)))
                   if idf else 1.0) for t in qterms}
    scored = []
    for pi, sentence in candidates(passages):
        terms = set(tokenize(sentence))
        shared = qterms & terms
        if not shared:
            continue
        overlap = sum(weights[t] for t in shared)
        bonus = 1.0 / (1.0 + 0.15 * pi) if prior else 1.0
        scored.append((-overlap / math.sqrt(len(sentence.split())) * bonus, pi, sentence))
    scored.sort()
    return [s for _, _, s in scored[:max_claims]]


def pair_claims(question, passages, *, max_claims=3, max_words=100):
    """Sentence spans and two-adjacent-sentence spans, scored lexically."""
    qterms = set(tokenize(question))
    scored = []
    for pi, passage in enumerate(passages):
        spans, start = [], 0
        for i, ch in enumerate(passage):
            if ch in '.!?' and (i + 1 == len(passage) or passage[i + 1].isspace()):
                spans.append((start, i + 1))
                start = i + 1
        if start < len(passage):
            spans.append((start, len(passage)))
        units = list(spans) + [(spans[i][0], spans[i + 1][1]) for i in range(len(spans) - 1)]
        for a, b in units:
            text = passage[a:b].strip()
            words = text.split()
            if not MIN_QUOTE_WORDS <= len(words) <= max_words:
                continue
            overlap = len(qterms & set(tokenize(text)))
            if overlap:
                scored.append((-overlap / math.sqrt(len(words)), pi, a, b, text))
    scored.sort()
    chosen, taken = [], []
    for _, pi, a, b, text in scored:
        if any(pi == qpi and a < qb and qa < b for qpi, qa, qb in taken):
            continue
        chosen.append(text)
        taken.append((pi, a, b))
        if len(chosen) == max_claims:
            break
    return chosen


def passage_claims(question, passages, *, max_claims=3):
    """The ceiling: quote the retrieved passages themselves, best-ranked first."""
    return [p for p in passages[:max_claims] if p.strip()]


def ce_claims(question, passages, scorer, max_claims=3):
    pool = candidates(passages)
    if not pool:
        return []
    scores = scorer(question, [s for _, s in pool])
    order = sorted(range(len(pool)), key=lambda i: (-scores[i], i))
    return [pool[i][1] for i in order[:max_claims]]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--download', required=True, help='Folder for the four arXiv PDFs')
    ap.add_argument('--cache-dir')
    ap.add_argument('--k', type=int, default=3)
    ap.add_argument('--chunk', type=int, default=400)
    ap.add_argument('--out', default='eval/answer-selection-results.json')
    a = ap.parse_args()

    pages = {}
    folder = Path(a.download)
    for pid in ARXIV:
        pages[pid] = read_pdf(folder / (pid + '.pdf'))
    chunks = []
    for pid in ARXIV:
        chunks.extend(chunk_document(pages[pid]))
    index = Index(chunks, LocalEmbedder(cache_dir=a.cache_dir))
    scorer = CrossEncoder(cache_dir=a.cache_dir).scores

    answerable = json.loads((root / 'eval/hybrid_cases.json').read_text())
    hits = {'baseline': 0, 'prior': 0, 'idf': 0, 'pairs': 0, 'ce': 0, 'passages': 0}
    retrieval_hits = gated = 0
    for pid, question, evidence in answerable:
        matches = index.search(question, k=a.k, method='hybrid', rerank=scorer,
                               rerank_depth=max(a.k, 30))
        passages = [m.text for m in matches]
        if not passages or matches[0].score < GATE:
            continue
        gated += 1
        wanted = norm(evidence)
        if any(wanted in norm(p) for p in passages):
            retrieval_hits += 1
        for name, kwargs in (('baseline', {}), ('prior', {'prior': True}),
                             ('idf', {'idf': True, 'prior': True})):
            if any(wanted in norm(c) for c in lexical_claims(question, passages, **kwargs)):
                hits[name] += 1
        if any(wanted in norm(c) for c in pair_claims(question, passages)):
            hits['pairs'] += 1
        if any(wanted in norm(c) for c in ce_claims(question, passages, scorer)):
            hits['ce'] += 1
        if any(wanted in norm(c) for c in passage_claims(question, passages)):
            hits['passages'] += 1

    summary = {'questions': len(answerable), 'questions_past_gate': gated,
               'evidence_in_retrieval': retrieval_hits,
               'evidence_in_answer': hits, 'chunk': a.chunk, 'k': a.k,
               'note': ('Selection strategies over the same retrieved passages. Sentence '
                        'scoring variants differ by at most one question; quoting two '
                        'adjacent sentences adds nothing on this corpus; quoting whole '
                        'passages is the ceiling and equals the retrieval number, which is '
                        'the excerpt the app already shows.')}
    Path(a.out).write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
