"""Agent loop over the real MiniLM index and sample PDF, with a scripted model.
Needs the cached embedding model: set DOCCHAT_MODEL_CACHE to run."""
import json
import os
from pathlib import Path
import unittest

CACHE = os.environ.get('DOCCHAT_MODEL_CACHE')


@unittest.skipUnless(CACHE, 'set DOCCHAT_MODEL_CACHE to a directory holding the cached model')
class RealRetrievalAgent(unittest.TestCase):
    def test_agent_answers_from_real_retrieval(self):
        from docchat.agent import Agent, index_search
        from docchat.pdf import chunk_pages, read_pdf
        from docchat.search import Index, LocalEmbedder
        pdf = Path(__file__).resolve().parents[1] / 'samples/policy.pdf'
        index = Index(chunk_pages(read_pdf(pdf), size=300, overlap=50), LocalEmbedder(CACHE, offline=True))
        search = index_search(index)
        top = search('How long do I have to ask for my money back?')[0][1]
        quote = ' '.join(top.split()[2:9])
        steps = iter([{'tool': 'search_documents', 'args': {'query': 'How long do I have to ask for my money back?'}},
                      {'tool': 'finish', 'args': {'claims': [{'text': 'See policy.', 'source': 1, 'quote': quote}]}}])
        r = Agent(search, lambda m: json.dumps(next(steps))).run('Refund window?')
        self.assertEqual(r['status'], 'answered')
        self.assertTrue(r['passage_pages'])


if __name__ == '__main__':
    unittest.main()
