"""Gate calibration per retrieval mode on the hybrid-eval corpus.

The abstention gate compares the top passage's dense cosine to min_score,
whatever the retrieval mode. This script measures, per mode, whether a single
threshold separates answerable from unanswerable questions on the four-paper
corpus, and picks the per-mode default used by docchat.answer.mode_min_score.

Answerable questions: eval/hybrid_cases.json (31, author-written).
Unanswerable: eval/gate_unanswerable.json (15, author-written, absent topics).
Same small-corpus caveats as hybrid_eval.py: author-labelled, not a general
benchmark, one or two questions of difference is noise.

Run from repo root: python eval/gate_eval.py --download /tmp/corpus --rerank \
    --cache-dir /tmp/models --out eval/gate-results.json
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from docchat.hybrid import HybridRanker
from docchat.pdf import chunk_pages, read_pdf
from docchat.rerank import CrossEncoder, rerank
from docchat.search import LocalEmbedder, unit

root = Path(__file__).resolve().parents[1]
CHUNK = 300
ARXIV = ['1706.03762', '1810.04805', '2005.11401', '2210.03629']
norm = lambda s: re.sub(r'\s+', ' ', s)


def confusion(rows, threshold):
    """rows: (top1_cosine, top1_relevant). Count the four gate outcomes."""
    out = {'answered_relevant': 0, 'answered_irrelevant': 0,
           'abstained_relevant': 0, 'abstained_irrelevant': 0}
    for score, relevant in rows:
        key = ('answered' if score >= threshold else 'abstained') + \
              ('_relevant' if relevant else '_irrelevant')
        out[key] += 1
    return out


def pick_threshold(rows):
    """Lowest threshold with zero wrong answers; then fewest missed answers.
    Falls back to the best-accuracy threshold if none is clean."""
    best = None
    for step in range(200, 601):
        t = step / 1000
        c = confusion(rows, t)
        wrong, missed = c['answered_irrelevant'], c['abstained_relevant']
        correct = c['answered_relevant'] + c['abstained_irrelevant']
        candidate = (wrong, missed, -correct, t)
        if best is None or candidate < best:
            best = candidate
    return best[3], confusion(rows, best[3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--download', required=True)
    ap.add_argument('--cache-dir')
    ap.add_argument('--offline', action='store_true')
    ap.add_argument('--out')
    ap.add_argument('--rerank', action='store_true')
    ap.add_argument('--rerank-depth', type=int, default=30)
    a = ap.parse_args()
    folder = Path(a.download)
    folder.mkdir(parents=True, exist_ok=True)
    hashes, chunks, owner = {}, [], []
    for pid in ARXIV:
        f = folder / (pid + '.pdf')
        if not f.exists():
            urllib.request.urlretrieve('https://arxiv.org/pdf/' + pid, f)
        hashes[pid] = hashlib.sha256(f.read_bytes()).hexdigest()
        for c in chunk_pages(read_pdf(f), size=CHUNK, overlap=50):
            chunks.append(c)
            owner.append(pid)
    texts = [norm(c.text) for c in chunks]
    emb = LocalEmbedder(a.cache_dir, a.offline)
    vectors = [unit(v) for v in emb.embed([c.text for c in chunks])]
    ranker = HybridRanker([c.text for c in chunks], vectors)
    enc = CrossEncoder(a.cache_dir, a.offline) if a.rerank else None
    methods = list(ranker.METHODS) + (['hybrid+rerank'] if enc else [])
    rows = {m: [] for m in methods}
    answerable = json.loads((root / 'eval/hybrid_cases.json').read_text())
    unanswerable = json.loads((root / 'eval/gate_unanswerable.json').read_text())
    skipped = []
    questions = []
    for pid, question, evidence in answerable:
        relevant = {i for i, (x, o) in enumerate(zip(texts, owner))
                    if o == pid and norm(evidence) in x}
        if not relevant:
            skipped.append(question)
            continue
        questions.append((question, relevant))
    for question in unanswerable:
        questions.append((question, set()))

    def cosine(i, query):
        return max(-1.0, min(1.0, sum(x * y for x, y in zip(query, vectors[i]))))

    for question, relevant in questions:
        answerable_q = bool(relevant)
        qv = unit(emb.embed([question])[0])
        for m in ranker.METHODS:
            order = ranker.order(question, qv, m)
            if order:
                top = order[0]
                rows[m].append((round(cosine(top, qv), 4), top in relevant))
            else:
                # No candidates: the gate abstains. For an answerable question
                # that is a miss; for an unanswerable one a correct abstain.
                rows[m].append((-1.0, answerable_q))
        if enc:
            cand = ranker.order(question, qv, 'hybrid', depth=a.rerank_depth)
            if cand:
                order = rerank(question, [(i, chunks[i].text) for i in cand], enc.scores)
                top = order[0]
                ce = enc.scores(question, [chunks[top].text])[0]
                rows['hybrid+rerank'].append((round(cosine(top, qv), 4), top in relevant, round(float(ce), 4)))
            else:
                rows['hybrid+rerank'].append((-1.0, answerable_q, None))

    per_mode = {}
    for m, data in rows.items():
        cosine_rows = [(s, r) for s, r, *rest in data]
        threshold, counts = pick_threshold(cosine_rows)
        entry = {'picked_threshold': threshold, 'counts_at_picked': counts,
                 'counts_at_dense_default_0.34': confusion(cosine_rows, 0.34),
                 'top1_cosines': cosine_rows}
        ce_rows = [(rest[0], r) for s, r, *rest in data if rest and rest[0] is not None]
        if ce_rows:
            lo, hi = min(s for s, _ in ce_rows), max(s for s, _ in ce_rows)
            steps = [lo + (hi - lo) * i / 400 for i in range(401)]
            best = None
            for t in steps:
                c = confusion(ce_rows, t)
                wrong, missed = c['answered_irrelevant'], c['abstained_relevant']
                correct = c['answered_relevant'] + c['abstained_irrelevant']
                candidate = (wrong, missed, -correct, t)
                if best is None or candidate < best:
                    best = candidate
            entry['cross_encoder_gate'] = {'picked_threshold': round(best[3], 4),
                                           'counts_at_picked': confusion(ce_rows, best[3]),
                                           'top1_scores': ce_rows}
        per_mode[m] = entry
    result = {'corpus_sha256': hashes, 'chunks': len(chunks),
              'answerable': len(questions) - len(unanswerable),
              'unanswerable': len(unanswerable),
              'questions_skipped_no_evidence_chunk': skipped,
              'rerank_model': enc.model_name if enc else None,
              'per_mode': per_mode,
              'note': 'Gate compares top-1 dense cosine per mode. Author-labelled, 4 papers, 46 questions; thresholds are a measured starting point for this corpus, not calibrated confidence.'}
    text = json.dumps(result, indent=2)
    print(text)
    if a.out:
        Path(a.out).write_text(text + '\n')


if __name__ == '__main__':
    main()
