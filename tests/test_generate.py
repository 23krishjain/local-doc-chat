import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from docchat.generate import OllamaChat, answer, build_messages, extractive, verify

P = ['Shipping is free for orders over fifty dollars and takes three days.',
     'Refunds are sent to the original payment method within five business days.']


def claim(text='x', source=1, quote='free for orders over fifty dollars'):
    return {'text': text, 'source': source, 'quote': quote}


def raw(*claims):
    return json.dumps({'claims': list(claims)})


class VerifyTests(unittest.TestCase):
    def test_verbatim_quote_is_kept(self):
        r = verify(raw(claim('Shipping is free over $50.')), P)
        self.assertEqual(r.status, 'answered')
        self.assertEqual(r.answer, 'Shipping is free over $50.')

    def test_whitespace_and_case_differences_are_tolerated(self):
        r = verify(raw(claim(quote='FREE for orders\n over   fifty dollars')), P)
        self.assertEqual(r.status, 'answered')

    def test_altered_quote_is_dropped(self):
        r = verify(raw(claim(quote='free for orders over sixty dollars')), P)
        self.assertEqual(r.status, 'rejected')
        self.assertIn('verbatim', r.dropped[0][0])

    def test_quote_from_wrong_passage_is_dropped(self):
        r = verify(raw(claim(source=2)), P)
        self.assertEqual(r.status, 'rejected')

    def test_partial_keeps_only_verified(self):
        r = verify(raw(claim('good'), claim('bad', quote='made up words that are not there')), P)
        self.assertEqual(r.status, 'answered')
        self.assertEqual([c['text'] for c in r.claims], ['good'])
        self.assertEqual(len(r.dropped), 1)

    def test_short_quote_does_not_count(self):
        self.assertEqual(verify(raw(claim(quote='free for')), P).status, 'rejected')

    def test_bad_source_numbers(self):
        for src in (0, 3, '1', True, None, 1.0):
            self.assertEqual(verify(raw(claim(source=src)), P).status, 'rejected', src)

    def test_empty_claims_is_abstention(self):
        self.assertEqual(verify('{"claims":[]}', P).status, 'abstained')

    def test_malformed_outputs_are_rejected_not_raised(self):
        for bad in ('not json', '[]', '{"claims":"x"}', '{}', None, '{"claims":[1,"a"]}'):
            self.assertEqual(verify(bad, P).status, 'rejected', bad)

    def test_extra_claims_are_capped(self):
        r = verify(raw(*[claim()] * 25), P)
        self.assertEqual(len(r.claims), 10)


class PromptTests(unittest.TestCase):
    def test_passages_are_numbered_and_question_included(self):
        m = build_messages(' Is shipping free? ', P)
        self.assertIn('[1] Shipping', m[1]['content'])
        self.assertIn('[2] Refunds', m[1]['content'])
        self.assertTrue(m[1]['content'].endswith('Question: Is shipping free?'))

    def test_validation(self):
        with self.assertRaises(ValueError):
            build_messages('  ', P)
        with self.assertRaises(ValueError):
            build_messages('q', [])


class FakeOllama(BaseHTTPRequestHandler):
    seen = []
    reply = None

    def do_POST(self):
        body = self.rfile.read(int(self.headers['Content-Length']))
        FakeOllama.seen.append((self.path, json.loads(body)))
        out = FakeOllama.reply
        data = out if isinstance(out, bytes) else json.dumps(out).encode()
        self.send_response(200)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


class ClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(('127.0.0.1', 0), FakeOllama)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = 'http://127.0.0.1:%d' % cls.server.server_port

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_end_to_end_with_fake_server(self):
        FakeOllama.seen.clear()
        FakeOllama.reply = {'message': {'content': raw(claim('Free over $50.'))}}
        r = answer('Is shipping free?', P, OllamaChat('m', self.url))
        self.assertEqual(r.status, 'answered')
        path, sent = FakeOllama.seen[0]
        self.assertEqual(path, '/api/chat')
        self.assertFalse(sent['stream'])
        self.assertEqual(sent['format'], 'json')
        self.assertEqual(sent['options']['temperature'], 0)

    def test_server_reply_shapes(self):
        FakeOllama.reply = {'nope': 1}
        with self.assertRaises(RuntimeError):
            OllamaChat('m', self.url)([{'role': 'user', 'content': 'x'}])
        FakeOllama.reply = b'x' * (256 * 1024 + 10)
        with self.assertRaises(RuntimeError):
            OllamaChat('m', self.url)([{'role': 'user', 'content': 'x'}])

    def test_unreachable_server(self):
        with self.assertRaises(RuntimeError):
            OllamaChat('m', 'http://127.0.0.1:9', timeout=1)([{'role': 'user', 'content': 'x'}])

    def test_non_loopback_endpoints_refused(self):
        for bad in ('http://example.com:11434', 'https://127.0.0.1', 'http://10.0.0.5:11434', 'http://127.0.0.1.evil.com'):
            with self.assertRaises(ValueError, msg=bad):
                OllamaChat('m', bad)
        OllamaChat('m', 'http://localhost:11434')



class RagTests(unittest.TestCase):
    def test_retrieval_feeds_generation_and_pages_are_reported(self):
        from docchat.generate import rag_answer
        from docchat.pdf import Chunk
        from docchat.search import Index

        class Emb:
            def embed(self, texts):
                return [(1.0, 0.0) if 'ship' in t.lower() else (0.0, 1.0) for t in texts]

        index = Index([Chunk(1, 0, 10, P[0]), Chunk(2, 0, 10, P[1])], Emb())
        seen = {}

        def gen(messages):
            seen['prompt'] = messages[1]['content']
            return raw(claim('Free over $50.'))

        r, matches = rag_answer(index, 'Does shipping cost?', gen, k=1, method='hybrid')
        self.assertEqual(r.status, 'answered')
        self.assertEqual([m.page for m in matches], [1])
        self.assertIn('[1] Shipping', seen['prompt'])
        self.assertNotIn('Refunds', seen['prompt'])


class ExtractiveTests(unittest.TestCase):
    def test_picks_overlapping_sentence_verbatim(self):
        r = extractive('How much does shipping cost?', P)
        self.assertEqual(r.status, 'answered')
        self.assertEqual(len(r.claims), 1)
        c = r.claims[0]
        self.assertEqual(c['text'], P[0])
        self.assertEqual(c['quote'], P[0])
        self.assertEqual(c['source'], 1)
        self.assertIn(c['quote'], P[0])

    def test_every_claim_text_is_its_quote(self):
        r = extractive('shipping refunds', P, max_claims=5)
        self.assertEqual(r.status, 'answered')
        for c in r.claims:
            self.assertEqual(c['text'], c['quote'])
            self.assertIn(c['quote'], P[c['source'] - 1])

    def test_abstains_when_no_sentence_shares_content_terms(self):
        r = extractive('Do you sell pizza?', P)
        self.assertEqual(r.status, 'abstained')
        self.assertEqual(r.claims, [])

    def test_abstains_on_stopword_only_question(self):
        r = extractive('what is the', P)
        self.assertEqual(r.status, 'abstained')

    def test_better_ranked_passage_wins_a_tie(self):
        same = 'Shipping is free for orders over fifty dollars today.'
        r = extractive('shipping orders', ['Unrelated words here.', same, same], max_claims=1)
        self.assertEqual(r.status, 'answered')
        self.assertEqual(r.claims[0]['source'], 2)   # the better-ranked of the two

    def test_the_prior_does_not_override_a_clearly_better_sentence(self):
        weak = 'Shipping is mentioned in passing here.'
        strong = 'Shipping orders over fifty dollars are free and ship within one day.'
        r = extractive('shipping orders fifty dollars', [weak, strong], max_claims=1)
        self.assertEqual(r.status, 'answered')
        self.assertEqual(r.claims[0]['source'], 2)

    def test_max_claims_caps_output(self):
        r = extractive('shipping refunds orders payment', P, max_claims=1)
        self.assertEqual(len(r.claims), 1)

    def test_short_sentences_never_become_claims(self):
        passages = ['Yes. Shipping is free for every order placed today.']
        r = extractive('shipping', passages)
        quotes = [c['quote'] for c in r.claims]
        self.assertNotIn('Yes.', quotes)
        self.assertIn('Shipping is free for every order placed today.', quotes)

    def test_decimals_do_not_end_a_sentence(self):
        passages = ['For the base model, we use a rate of Pdrop = 0.1 in every layer.']
        r = extractive('What dropout rate was used for the base model?', passages)
        self.assertEqual(r.status, 'answered')
        self.assertIn('Pdrop = 0.1', r.claims[0]['quote'])

    def test_abbreviations_do_not_end_a_sentence(self):
        passages = ['See e.g. the appendix for the full table of results.']
        r = extractive('Where is the full table of results?', passages)
        self.assertEqual(r.status, 'answered')
        self.assertIn('appendix', r.claims[0]['quote'])
        self.assertGreater(len(r.claims[0]['quote'].split()), 4)

    def test_newlines_do_not_split_a_sentence(self):
        passages = ['Refunds and support\nRefund requests must be made within 7 days.']
        r = extractive('What is the refund window?', passages)
        self.assertEqual(r.status, 'answered')
        self.assertIn('within 7 days', r.claims[0]['quote'])

    def test_passage_without_punctuation_is_one_candidate(self):
        passages = ['free shipping on orders over fifty dollars']
        r = extractive('shipping orders', passages)
        self.assertEqual(r.status, 'answered')
        self.assertEqual(r.claims[0]['quote'], passages[0])

    def test_validation(self):
        with self.assertRaises(ValueError):
            extractive('', P)
        with self.assertRaises(ValueError):
            extractive('q', [])
        with self.assertRaises(ValueError):
            extractive('q', P, max_claims=0)

    def test_rag_extractive_end_to_end(self):
        from docchat.generate import rag_extractive
        from docchat.pdf import Chunk
        from docchat.search import Index

        class Emb:
            def embed(self, texts):
                return [(1.0, 0.0) if 'ship' in t.lower() else (0.0, 1.0) for t in texts]

        index = Index([Chunk(1, 0, 10, P[0]), Chunk(2, 0, 10, P[1])], Emb())
        r, matches = rag_extractive(index, 'Does shipping cost?', k=1, method='hybrid')
        self.assertEqual(r.status, 'answered')
        self.assertEqual([m.page for m in matches], [1])
        self.assertEqual(r.claims[0]['quote'], P[0])
        r2, matches2 = rag_extractive(index, 'unrelated zucchini harvest', k=1, method='hybrid')
        self.assertEqual(r2.status, 'abstained')


if __name__ == '__main__':
    unittest.main()
