"""Offline composition over an ask() result: no model, no filesystem."""
import unittest

from docchat.library import compose_answer

SHA = 'ab' * 32


def answer_with(*texts):
    return {'status': 'answered',
            'citations': [{'page': i + 1, 'start': 0, 'end': len(t), 'text': t,
                           'score': 0.9, 'source_sha256': SHA}
                          for i, t in enumerate(texts)]}


P = ['Shipping is free for orders over fifty dollars and takes three days.',
     'Refunds are sent to the original payment method within five business days.']


class ComposeTests(unittest.TestCase):
    def test_claims_are_verbatim_and_carry_page_and_hash(self):
        out = compose_answer('How much does shipping cost?', answer_with(*P))
        self.assertEqual(out['composer'], 'extractive')
        self.assertEqual(out['status'], 'answered')
        self.assertEqual(len(out['claims']), 1)
        claim = out['claims'][0]
        self.assertEqual(claim['text'], claim['quote'])
        self.assertEqual(claim['quote'], P[0])
        self.assertEqual(claim['page'], 1)
        self.assertEqual(claim['source_sha256'], SHA)
        self.assertIn(claim['quote'], P[claim['passage'] - 1])

    def test_second_passage_maps_to_its_own_citation(self):
        out = compose_answer('refunds payment method', answer_with(*P))
        self.assertEqual(out['status'], 'answered')
        claim = out['claims'][0]
        self.assertEqual(claim['passage'], 2)
        self.assertEqual(claim['page'], 2)
        self.assertIn('Refunds', claim['quote'])

    def test_abstains_when_no_cited_sentence_matches(self):
        out = compose_answer('pizza delivery times', answer_with(*P))
        self.assertEqual(out['status'], 'abstained')
        self.assertEqual(out['claims'], [])

    def test_abstains_with_no_citations(self):
        out = compose_answer('anything', {'status': 'insufficient_evidence', 'citations': []})
        self.assertEqual(out['status'], 'abstained')
        self.assertEqual(out['claims'], [])

    def test_max_claims_is_respected(self):
        both = 'Shipping is free for orders over fifty dollars. Refunds are sent within five business days.'
        out = compose_answer('shipping refunds', answer_with(both), max_claims=1)
        self.assertEqual(len(out['claims']), 1)

    def test_warning_says_the_quote_may_not_answer(self):
        out = compose_answer('shipping', answer_with(*P))
        self.assertIn('does not answer', out['warning'])


if __name__ == '__main__':
    unittest.main()
