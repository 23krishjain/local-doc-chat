"""End-to-end: real PDF -> real MiniLM + cross-encoder -> HTTP API. Needs DOCCHAT_MODEL_CACHE."""
import os
from pathlib import Path
import tempfile
import unittest

CACHE = os.environ.get('DOCCHAT_MODEL_CACHE')


@unittest.skipUnless(CACHE, 'set DOCCHAT_MODEL_CACHE to a directory holding the cached models')
class RealModelApi(unittest.TestCase):
    def test_hybrid_and_rerank_over_http_with_real_models(self):
        from starlette.testclient import TestClient
        from docchat.api import create_app
        from docchat.library import Library
        pdf = (Path(__file__).resolve().parents[1] / 'samples/policy.pdf').read_bytes()
        with tempfile.TemporaryDirectory() as d:
            lib = Library(d, cache_dir=CACHE, offline=True)
            client = TestClient(create_app(lib))
            self.assertEqual(client.post('/documents', content=pdf).status_code, 201)
            q = 'How long do I have to ask for my money back?'
            seen = {}
            for name, body in {'dense': {}, 'hybrid': {'method': 'hybrid'},
                               'hybrid+rerank': {'method': 'hybrid', 'rerank': True}}.items():
                r = client.post('/ask', json={'question': q, **body})
                self.assertEqual(r.status_code, 200, r.text)
                seen[name] = r.json()
            self.assertTrue(seen['hybrid+rerank']['rerank'])
            for out in seen.values():
                self.assertEqual(out['status'], 'answered')
                self.assertEqual(out['citations'][0]['page'], 2)  # refund policy is on page 2
            self.assertEqual(client.post('/ask', json={'question': q, 'method': 'x'}).status_code, 422)


if __name__ == '__main__':
    unittest.main()
