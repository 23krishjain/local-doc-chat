import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import docchat.library as libmod
from docchat.library import Library
from docchat.pdf import DocumentError
from pdf_fixtures import make_pdf


class StubEmbedder:
    def __init__(self, table):
        self.table = table
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return [self.table[t] for t in texts]


def pdf_bytes(tmp, name, texts):
    path = Path(tmp) / name
    make_pdf(path, texts)
    return path.read_bytes()


def only_text(pages):
    """Single-chunk fixture text, mirroring the parser's exact output."""
    return pages


class LibraryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = Path(self.tmp.name) / 'store'
        self.alpha = pdf_bytes(self.tmp.name, 'a.pdf', ['alpha fee'])
        self.beta = pdf_bytes(self.tmp.name, 'b.pdf', ['beta refund'])
        self.sha_a = hashlib.sha256(self.alpha).hexdigest()
        self.sha_b = hashlib.sha256(self.beta).hexdigest()
        # Parse once to learn the exact chunk text the parser produces.
        from docchat.pdf import read_pdf, chunk_pages
        pages_a = read_pdf(Path(self.tmp.name) / 'a.pdf')
        pages_b = read_pdf(Path(self.tmp.name) / 'b.pdf')
        self.text_a = chunk_pages(pages_a, size=500, overlap=75)[0].text
        self.text_b = chunk_pages(pages_b, size=500, overlap=75)[0].text
        self.embedder = StubEmbedder({self.text_a: [1.0, 0.0],
                                      self.text_b: [0.0, 1.0],
                                      'q': [0.0, 1.0], 'q2': [1.0, 1.0]})

    def library(self, **kwargs):
        return Library(self.store, embedder=self.embedder, **kwargs)

    def test_add_persists_and_reuses_trusted_cache(self):
        lib = self.library()
        first = lib.add_bytes(self.alpha)
        self.assertTrue(first['embedded'])
        self.assertTrue((self.store / (self.sha_a + '.json')).exists())
        calls = self.embedder.calls
        second = lib.add_bytes(self.alpha)
        self.assertFalse(second['embedded'])
        self.assertEqual(self.embedder.calls, calls)

    def test_chunks_are_sentence_aware(self):
        sentences = [
            'Shipping is free for orders over fifty dollars and takes three days.',
            'Refunds take five business days and need the original receipt.',
            'The dropout rate Pdrop = 0.1 applies to every layer of the model.',
            'Support answers messages between nine in the morning and five in the evening.',
            'Bulk orders of more than a hundred units get a separate price list.',
            'Damaged items must be photographed before they are returned to the warehouse.',
            'Every request gets a ticket number so the history stays in one place.',
        ]
        data = pdf_bytes(self.tmp.name, 'sentences.pdf', [' '.join(sentences)])
        from docchat.pdf import chunk_document, read_pdf
        page_text = read_pdf(Path(self.tmp.name) / 'sentences.pdf')[0].text
        made = chunk_document([read_pdf(Path(self.tmp.name) / 'sentences.pdf')[0]])
        self.assertGreater(len(made), 1)
        for chunk in made:
            self.embedder.table.setdefault(chunk.text, [0.0, 1.0])
        lib = self.library()
        lib.add_bytes(data)
        chunks = lib.index().chunks
        self.assertEqual(len(chunks), len(made))
        for chunk in chunks:
            self.assertEqual(page_text[chunk.start:chunk.end], chunk.text)
            self.assertIn(chunk.text.strip()[-1], '.!?', 'chunk ends mid-sentence')
        self.assertTrue(any('Pdrop = 0.1' in c.text for c in chunks))

    def test_cache_written_by_the_older_chunking_is_rebuilt(self):
        lib = self.library()
        first = lib.add_bytes(self.alpha)
        self.assertTrue(first['embedded'])
        cache_path = self.store / (self.sha_a + '.json')
        payload = json.loads(cache_path.read_text())
        payload['version'] = libmod.CACHE_VERSION - 1
        cache_path.write_text(json.dumps(payload))
        again = self.library().add_bytes(self.alpha)
        self.assertTrue(again['embedded'], 'an old cache version must be recomputed')

    def test_index_loads_without_embedder(self):
        self.library().add_bytes(self.alpha)
        fresh = Library(self.store)  # no embedder: cache must suffice
        index = fresh.index()
        self.assertEqual(len(index.chunks), 1)
        self.assertEqual(index.chunks[0].source, self.sha_a)

    def test_ask_cites_owning_document(self):
        lib = self.library()
        lib.add_bytes(self.alpha)
        lib.add_bytes(self.beta)
        out = lib.ask('q', 0.5)
        self.assertEqual(out['status'], 'answered')
        self.assertEqual(out['documents'], 2)
        self.assertEqual(out['citations'][0]['source_sha256'], self.sha_b)
        self.assertEqual(out['citations'][0]['text'], self.text_b)

    def test_ask_hybrid_and_rerank_options(self):
        class Reverse:
            """Scores the 'alpha' passage higher regardless of embeddings."""
            calls = []

            def scores(self, query, passages):
                Reverse.calls.append((query, list(passages)))
                return [1.0 if 'alpha' in p else 0.0 for p in passages]
        lib = Library(self.store, embedder=self.embedder, reranker=Reverse())
        lib.add_bytes(self.alpha)
        lib.add_bytes(self.beta)
        plain = lib.ask('q', 0.0, k=2)
        self.assertEqual((plain['method'], plain['rerank']), ('dense', False))
        self.assertEqual(plain['citations'][0]['source_sha256'], self.sha_b)
        self.assertEqual(Reverse.calls, [])
        reranked = lib.ask('q', 0.0, k=2, rerank=True)
        self.assertTrue(reranked['rerank'])
        self.assertEqual(reranked['citations'][0]['source_sha256'], self.sha_a)
        self.assertEqual(len(Reverse.calls[0][1]), 2)
        # Dense prefers beta for this query vector; the word 'alpha' only matches
        # document alpha lexically, so hybrid fusion should surface alpha first.
        self.embedder.table['alpha'] = [0.0, 1.0]
        self.assertEqual(lib.ask('alpha', 0.0, k=2)['citations'][0]['source_sha256'], self.sha_b)
        hybrid = lib.ask('alpha', 0.0, k=2, method='hybrid')
        self.assertEqual(hybrid['method'], 'hybrid')
        self.assertEqual(hybrid['citations'][0]['source_sha256'], self.sha_a)

    def test_ask_option_validation(self):
        lib = self.library()
        lib.add_bytes(self.alpha)
        for kwargs in ({'method': 'fuzzy'}, {'rerank': 'yes'}, {'rerank': 1},
                       {'gate': 'fuzzy'}, {'gate': 'ce'},  # ce needs rerank=True
                       {'gate': 'ce', 'rerank': True, 'ce_min_score': 'high'},
                       {'gate': 'ce', 'rerank': True, 'ce_min_score': float('nan')},
                       {'compose': 'yes'}, {'compose': 1},
                       {'compose': True, 'max_claims': 0},
                       {'compose': True, 'max_claims': 11},
                       {'compose': True, 'max_claims': True}):
            with self.assertRaises(ValueError):
                lib.ask('q', 0.5, **kwargs)

    def test_compose_returns_verbatim_sentences_with_page_and_hash(self):
        from docchat.pdf import read_pdf, chunk_pages
        long_text = 'Shipping is free for orders over fifty dollars and takes three days.'
        gamma = pdf_bytes(self.tmp.name, 'g.pdf', [long_text])
        text_g = chunk_pages(read_pdf(Path(self.tmp.name) / 'g.pdf'),
                             size=500, overlap=75)[0].text
        self.embedder.table[text_g] = [0.0, 1.0]
        self.embedder.table['how much does shipping cost'] = [0.0, 1.0]
        lib = self.library()
        lib.add_bytes(self.alpha)
        lib.add_bytes(gamma)
        out = lib.ask('how much does shipping cost', 0.5, compose=True)
        self.assertEqual(out['status'], 'answered')
        composed = out['composed']
        self.assertEqual(composed['composer'], 'extractive')
        self.assertEqual(composed['status'], 'answered')
        claim = composed['claims'][0]
        cited = out['citations'][claim['passage'] - 1]
        self.assertEqual(claim['text'], claim['quote'])
        self.assertIn(claim['quote'], cited['text'])
        self.assertEqual(claim['page'], cited['page'])
        self.assertEqual(claim['source_sha256'], cited['source_sha256'])
        # Opting out leaves the payload exactly as before.
        self.assertNotIn('composed', lib.ask('how much does shipping cost', 0.5))

    def test_compose_abstains_when_the_gate_finds_nothing(self):
        lib = self.library()
        lib.add_bytes(self.alpha)
        out = lib.ask('q', 0.99, compose=True)
        self.assertEqual(out['status'], 'insufficient_evidence')
        # compose=True always returns a composed block, so a client has one
        # shape to read; an empty claim list here means the gate found nothing.
        self.assertEqual(out['composed']['status'], 'abstained')
        self.assertEqual(out['composed']['claims'], [])

    def test_ce_gate_abstains_below_threshold(self):
        class Low:
            def scores(self, query, passages):
                return [2.0 for _ in passages]
        lib = Library(self.store, embedder=self.embedder, reranker=Low())
        lib.add_bytes(self.alpha)
        out = lib.ask('q', 0.0, k=1, rerank=True, gate='ce', ce_min_score=8.0)
        self.assertEqual(out['status'], 'insufficient_evidence')
        self.assertEqual(out['gate'], 'ce')
        self.assertEqual(out['ce_score'], 2.0)
        self.assertEqual(out['ce_min_score'], 8.0)
        self.assertEqual(out['citations'], [])
        self.assertEqual(len(out['nearest_evidence']), 1)

    def test_ce_gate_answers_above_threshold(self):
        class High:
            def scores(self, query, passages):
                return [9.5 for _ in passages]
        lib = Library(self.store, embedder=self.embedder, reranker=High())
        lib.add_bytes(self.alpha)
        # Cosine for 'q' against alpha is 0, which the 0.34 cosine default
        # would abstain on; the CE gate decides instead.
        out = lib.ask('q', rerank=True, gate='ce')
        self.assertEqual(out['status'], 'answered')
        self.assertEqual(out['ce_score'], 9.5)
        self.assertEqual(out['citations'][0]['source_sha256'], self.sha_a)

    def test_cosine_gate_reports_gate_fields(self):
        lib = self.library()
        lib.add_bytes(self.alpha)
        out = lib.ask('q', 0.0)
        self.assertEqual(out['gate'], 'cosine')
        self.assertIsNone(out['ce_score'])
        self.assertIsNone(out['ce_min_score'])

    def test_empty_library_with_rerank_does_not_load_a_model(self):
        out = self.library().ask('q', 0.5, rerank=True)
        self.assertEqual(out['status'], 'insufficient_evidence')

    def test_abstains_with_per_document_provenance(self):
        lib = self.library()
        lib.add_bytes(self.alpha)
        lib.add_bytes(self.beta)
        # q2 scores ~0.707 against both docs, below a 0.9 gate.
        out = lib.ask('q2', 0.9)
        self.assertEqual(out['status'], 'insufficient_evidence')
        sources = {e['source'] for e in out['nearest_evidence']}
        self.assertEqual(sources, {self.sha_a, self.sha_b})

    def test_corrupt_cache_fails_loud_then_repairs_on_add(self):
        lib = self.library()
        lib.add_bytes(self.alpha)
        (self.store / (self.sha_a + '.json')).write_text('not json')
        with self.assertRaises(DocumentError):
            lib.index()
        with self.assertRaises(DocumentError):
            lib.documents()
        repaired = lib.add_bytes(self.alpha)
        self.assertTrue(repaired['embedded'])
        self.assertEqual(len(lib.documents()), 1)

    def test_model_mismatch_reembeds(self):
        lib = self.library()
        lib.add_bytes(self.alpha)
        path = self.store / (self.sha_a + '.json')
        payload = json.loads(path.read_text())
        payload['model'] = 'some-other-model'
        path.write_text(json.dumps(payload))
        calls = self.embedder.calls
        self.assertTrue(lib.add_bytes(self.alpha)['embedded'])
        self.assertGreater(self.embedder.calls, calls)

    def test_tampered_vector_rejected(self):
        lib = self.library()
        lib.add_bytes(self.alpha)
        path = self.store / (self.sha_a + '.json')
        payload = json.loads(path.read_text())
        payload['chunks'][0]['vector'][0] = float('nan')
        path.write_text(json.dumps(payload))
        with self.assertRaises(DocumentError):
            lib.index()

    def test_vector_store_wiring(self):
        lib = self.library()
        lib.add_bytes(self.alpha)
        lib.add_bytes(self.beta)
        self.assertTrue((self.store / 'vectors.sqlite3').exists())
        # Restart without an embedder: vectors load from the shared store,
        # and citation offsets survive the meta round-trip.
        fresh = Library(self.store)
        out = fresh.index()
        self.assertEqual(len(out.chunks), 2)
        by_source = {c.source: c for c in out.chunks}
        self.assertEqual((by_source[self.sha_a].page,
                          by_source[self.sha_a].start,
                          by_source[self.sha_a].end),
                         (1, 0, len(self.text_a)))

    def test_json_only_library_migrates_to_store(self):
        lib = self.library()
        lib.add_bytes(self.alpha)
        lib.add_bytes(self.beta)
        (self.store / 'vectors.sqlite3').unlink()  # pre-Day-18 library
        fresh = Library(self.store)
        index = fresh.index()  # migrates without an embedder
        self.assertTrue((self.store / 'vectors.sqlite3').exists())
        self.assertEqual(len(index.chunks), 2)
        out = self.library().ask('q', 0.0, k=1)
        self.assertEqual(out['citations'][0]['source_sha256'], self.sha_b)

    def test_remove_deletes_store_rows_and_orphans_are_excluded(self):
        lib = self.library()
        lib.add_bytes(self.alpha)
        lib.add_bytes(self.beta)
        self.assertTrue(lib.remove(self.sha_a))
        self.assertEqual([c.source for c in lib.index().chunks], [self.sha_b])
        # Orphan: store row whose JSON provenance disappeared outside remove().
        lib.remove(self.sha_b)
        lib.add_bytes(self.alpha)
        (self.store / (self.sha_a + '.json')).unlink()
        self.assertEqual(list(lib.index().chunks), [])
        self.assertFalse(lib.remove(self.sha_a))  # store cleaned anyway
        from docchat.vectorstore import VectorStore
        self.assertEqual(len(lib._vstore()), 0)

    def test_total_chunk_cap_enforced(self):
        lib = self.library()
        lib.add_bytes(self.alpha)
        with mock.patch.object(libmod, 'MAX_TOTAL_CHUNKS', 1):
            with self.assertRaises(DocumentError):
                lib.add_bytes(self.beta)
        lib.add_bytes(self.beta)  # under the real cap the add succeeds
        with mock.patch.object(libmod, 'MAX_TOTAL_CHUNKS', 1):
            with self.assertRaises(DocumentError):
                lib.index()

    def test_remove_validates_hash(self):
        lib = self.library()
        lib.add_bytes(self.alpha)
        self.assertTrue(lib.remove(self.sha_a))
        self.assertFalse(lib.remove(self.sha_a))
        for bad in ['../escape', '../../etc/passwd', 'A' * 64, 'zz' + '0' * 62, '']:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                lib.remove(bad)

    def test_empty_library_ask_abstains(self):
        out = self.library().ask('anything?', 0.5)
        self.assertEqual(out['status'], 'insufficient_evidence')
        self.assertEqual(out['documents'], 0)
        self.assertEqual(out['chunks'], 0)

    def test_oversize_input_rejected(self):
        with self.assertRaises(DocumentError):
            self.library().add_bytes(b'x' * (20 * 1024 * 1024 + 1))

    def test_citation_binding_detects_wrong_document(self):
        lib = self.library()
        lib.add_bytes(self.alpha)
        lib.add_bytes(self.beta)
        out = lib.ask('q', 0.5)
        citation = dict(out['citations'][0])
        self.assertTrue(Library._bound(libmod.Citation(**citation),
                                       lib.index(self.embedder).search('q', 3)))
        citation['source_sha256'] = self.sha_a  # quote is from beta, not alpha
        self.assertFalse(Library._bound(libmod.Citation(**citation),
                                        lib.index(self.embedder).search('q', 3)))


if __name__ == '__main__':
    unittest.main()
