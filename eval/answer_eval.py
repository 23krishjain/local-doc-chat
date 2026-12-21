"""Answer-level measurement of the offline extractive composer.

The retrieval study (hybrid_eval.py, gate_eval.py) stops at "did the retrieved
passages contain the labelled evidence". This script asks the next question:
once the extractive composer turns those passages into an answer, is the
labelled evidence still there?

Same corpus and same author-labelled questions as the gate study, so the numbers
sit next to it:
  - eval/hybrid_cases.json: 31 answerable (paper id, question, evidence string)
  - eval/gate_unanswerable.json: 15 questions on topics absent from the corpus

Two rates are reported, and the gap between them is the point:
  evidence_in_answer     the answer quotes the labelled evidence verbatim
  evidence_in_retrieval  the labelled evidence was in the retrieved passages
Composition can only lose evidence (it selects sentences), never invent it, so
evidence_in_answer <= evidence_in_retrieval is the sanity property.

Unanswerable questions are scored on abstention: an answer with no claims.
This measures evidence handling, NOT answer quality in general: a quoted
sentence that contains the evidence can still be a poor answer, and 46
author-labelled questions over four papers are a sanity check, not a benchmark.

--chunk/--overlap change the chunking and --rerank adds the cross-encoder before
composition. Keep --chunk small enough that a chunk stays under the embedder's
256-token limit: 600 characters of dense arXiv text already exceeds it and the
embedder refuses the batch.

Run from repo root:
  python eval/answer_eval.py --download /tmp/corpus --cache-dir /tmp/models \
      --out eval/answer-results.json
  python eval/answer_eval.py --download /tmp/corpus --cache-dir /tmp/models \
      --rerank --out eval/answer-rerank-results.json
"""
import argparse
import json
from pathlib import Path
import re
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from docchat.answer import DEFAULT_MIN_SCORE
from docchat.generate import extractive
from docchat.pdf import chunk_pages, chunk_pages_sentences, read_pdf
from docchat.rerank import CrossEncoder
from docchat.search import Index, LocalEmbedder

root = Path(__file__).resolve().parents[1]
CHUNK, OVERLAP = 300, 50
ARXIV = ['1706.03762', '1810.04805', '2005.11401', '2210.03629']
norm = lambda s: re.sub(r'\s+', ' ', s).strip().lower()


def load_corpus(folder, download):
    folder.mkdir(parents=True, exist_ok=True)
    pages = {}
    for pid in ARXIV:
        pdf = folder / (pid + '.pdf')
        if not pdf.exists():
            if not download:
                raise SystemExit('missing %s; pass --download to fetch the corpus' % pdf)
            urllib.request.urlretrieve('https://arxiv.org/pdf/' + pid, pdf)
        pages[pid] = read_pdf(pdf)
    return pages


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--download', required=True, help='Folder for the four arXiv PDFs')
    ap.add_argument('--cache-dir', help='Model cache directory')
    ap.add_argument('--k', type=int, default=3)
    ap.add_argument('--method', default='hybrid', choices=('dense', 'bm25', 'hybrid'))
    ap.add_argument('--out', default='eval/answer-results.json')
    ap.add_argument('--chunk', type=int, default=CHUNK, help='Chunk size in characters')
    ap.add_argument('--overlap', type=int, default=OVERLAP, help='Chunk overlap in characters')
    ap.add_argument('--rerank', action='store_true',
                    help='Rerank the first-stage candidates with the local cross-encoder')
    ap.add_argument('--rerank-depth', type=int, default=30)
    ap.add_argument('--chunker', choices=('chars', 'sentences'), default='chars',
                    help='chars: fixed character windows; sentences: pack whole sentences')
    ap.add_argument('--min-score', type=float, default=DEFAULT_MIN_SCORE,
                    help='Dense-cosine gate applied to the top match before composing, '
                         'as Library.ask does (the shipped path)')
    ap.add_argument('--no-gate', action='store_true',
                    help='Compose from the top-k whatever their scores: the raw composer')
    a = ap.parse_args()
    if not 1 <= a.k <= 20:
        raise SystemExit('--k must be 1-20')
    if a.no_gate:
        a.min_score = None

    if not 50 <= a.chunk <= 2000:
        raise SystemExit('--chunk must be 50-2000')
    if not 0 <= a.overlap < a.chunk:
        raise SystemExit('--overlap must be 0 up to chunk size')

    pages = load_corpus(Path(a.download), True)
    chunks = []
    for pid in ARXIV:
        if a.chunker == 'sentences':
            made = chunk_pages_sentences(pages[pid], target=a.chunk, overlap_sentences=1)
        else:
            made = chunk_pages(pages[pid], size=a.chunk, overlap=a.overlap)
        for chunk in made:
            chunks.append((pid, chunk))
    index = Index([c for _, c in chunks], LocalEmbedder(cache_dir=a.cache_dir))
    scorer = None
    if a.rerank:
        cross = CrossEncoder(cache_dir=a.cache_dir)
        scorer = cross.scores

    def compose(question, matches):
        """Same order as the app: gate first, then compose the surviving passages."""
        texts = [m.text for m in matches]
        if not texts:
            return None, []
        if a.min_score is not None and matches[0].score < a.min_score:
            return None, []
        result = extractive(question, texts)
        return result, [c['quote'] for c in result.claims]

    answerable = json.loads((root / 'eval/hybrid_cases.json').read_text())
    unanswerable = json.loads((root / 'eval/gate_unanswerable.json').read_text())

    rows = []
    for pid, question, evidence in answerable:
        matches = index.search(question, k=a.k, method=a.method, rerank=scorer,
                               rerank_depth=max(a.k, a.rerank_depth))
        texts = [m.text for m in matches]
        composed, claims = compose(question, matches)
        wanted = norm(evidence)
        rows.append({
            'question': question,
            'paper': pid,
            'evidence_in_retrieval': any(wanted in norm(t) for t in texts),
            'evidence_in_answer': any(wanted in norm(q) for q in claims),
            'claims': claims,
            'status': 'no_retrieval' if composed is None else composed.status,
        })

    abstained = []
    for question in unanswerable:
        matches = index.search(question, k=a.k, method=a.method, rerank=scorer,
                               rerank_depth=max(a.k, a.rerank_depth))
        composed, claims = compose(question, matches)
        abstained.append({'question': question, 'abstained': not claims,
                          'claims': claims})

    n = len(rows)
    hit_retrieval = sum(r['evidence_in_retrieval'] for r in rows)
    hit_answer = sum(r['evidence_in_answer'] for r in rows)
    n_unans = len(abstained)
    n_abstained = sum(r['abstained'] for r in abstained)
    summary = {
        'corpus': ARXIV,
        'chunks': len(chunks),
        'method': a.method,
        'k': a.k,
        'chunk': a.chunk,
        'chunker': a.chunker,
        'overlap': a.overlap,
        'rerank': bool(a.rerank),
        'gate_min_score': None if a.no_gate else a.min_score,
        'answerable_questions': n,
        'evidence_in_retrieval': hit_retrieval,
        'evidence_in_answer': hit_answer,
        'answerable_with_no_claims': sum(1 for r in rows if r['status'] == 'abstained'),
        'unanswerable_questions': n_unans,
        'unanswerable_abstained': n_abstained,
        'monotonic': hit_answer <= hit_retrieval,
        'note': ('Author-labelled questions over four papers; measures whether the labelled '
                 'evidence survives composition, not answer quality in general.'),
    }
    out = {'summary': summary, 'answerable': rows, 'unanswerable': abstained}
    Path(a.out).write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
