import json
import unittest

from docchat.agent import Agent, parse_action

DOCS = {'shipping': [(1, 'Shipping is free for orders over fifty dollars and takes three days.')],
        'refund': [(2, 'Refunds are sent to the original payment method within five business days.')]}


def search(q):
    return [h for k, v in DOCS.items() if k in q.lower() for h in v]


def script(*actions):
    it = iter(actions)
    log = []

    def gen(messages):
        log.append(list(messages))
        a = next(it)
        return a if isinstance(a, str) else json.dumps(a)
    gen.log = log
    return gen


def S(q):
    return {'tool': 'search_documents', 'args': {'query': q}}


def F(*claims):
    return {'tool': 'finish', 'args': {'claims': list(claims)}}


GOOD = {'text': 'Free over $50.', 'source': 1, 'quote': 'free for orders over fifty dollars'}


class AgentTests(unittest.TestCase):
    def test_search_then_finish_with_verified_quote(self):
        r = Agent(search, script(S('shipping cost'), F(GOOD))).run('Is shipping free?')
        self.assertEqual(r['status'], 'answered')
        self.assertEqual(r['passage_pages'], [1])
        self.assertEqual([t.get('tool') for t in r['trace']], ['search_documents', 'finish'])

    def test_tool_result_is_fed_back_with_numbering(self):
        gen = script(S('shipping'), F(GOOD))
        Agent(search, gen).run('q')
        self.assertIn('[1] (page 1) Shipping', gen.log[1][-1]['content'])

    def test_two_searches_number_passages_continuously(self):
        claim2 = {'text': 'Refund in 5 days.', 'source': 2, 'quote': 'within five business days'}
        r = Agent(search, script(S('shipping'), S('refund'), F(GOOD, claim2))).run('q')
        self.assertEqual(len(r['claims']), 2)
        self.assertEqual(r['passage_pages'], [1, 2])

    def test_invented_quote_is_dropped(self):
        bad = dict(GOOD, quote='free for orders over sixty dollars')
        r = Agent(search, script(S('shipping'), F(bad))).run('q')
        self.assertEqual(r['status'], 'rejected')
        self.assertEqual(r['dropped'], 1)

    def test_citing_a_passage_never_retrieved_is_dropped(self):
        r = Agent(search, script(S('shipping'), F(dict(GOOD, source=2)))).run('q')
        self.assertEqual(r['status'], 'rejected')

    def test_finish_without_retrieving_abstains(self):
        r = Agent(search, script(F(GOOD))).run('q')
        self.assertEqual(r['status'], 'abstained')

    def test_empty_claims_abstains(self):
        self.assertEqual(Agent(search, script(S('shipping'), F())).run('q')['status'], 'abstained')

    def test_step_limit_stops_a_looping_model(self):
        r = Agent(search, script(*[S('shipping %d' % i) for i in range(10)]), max_steps=3).run('q')
        self.assertEqual(r['status'], 'step_limit')
        self.assertEqual(r['steps'], 3)

    def test_repeated_identical_call_is_not_re_executed(self):
        calls = []
        r = Agent(lambda q: calls.append(q) or [], script(S('x'), S('x'), F())).run('q')
        self.assertEqual(calls, ['x'])
        self.assertEqual(r['steps'], 3)

    def test_invalid_output_recovers_then_gives_up(self):
        ok = Agent(search, script('not json', S('shipping'), F(GOOD))).run('q')
        self.assertEqual(ok['status'], 'answered')
        self.assertIn('error', ok['trace'][0])
        bad = Agent(search, script('x', '[]', '{"tool":"rm"}', F(GOOD))).run('q')
        self.assertEqual(bad['status'], 'rejected')

    def test_unknown_tool_and_bad_args(self):
        self.assertIsNotNone(parse_action('{"tool":"shell","args":{}}')[1])
        self.assertIsNotNone(parse_action('{"tool":"finish","args":[]}')[1])
        self.assertEqual(parse_action('{"tool":"finish"}')[0], {'tool': 'finish', 'args': {}})

    def test_read_page_only_for_returned_passages(self):
        gen = script(S('shipping'), {'tool': 'read_page', 'args': {'passage': 9}},
                     {'tool': 'read_page', 'args': {'passage': 1}}, F(GOOD))
        Agent(search, gen).run('q')
        self.assertIn('already returned', gen.log[2][-1]['content'])
        self.assertIn('[1] Shipping', gen.log[3][-1]['content'])

    def test_blank_search_query_is_reported_not_run(self):
        calls = []
        Agent(lambda q: calls.append(q) or [], script(S('  '), F())).run('q')
        self.assertEqual(calls, [])

    def test_validation(self):
        with self.assertRaises(ValueError):
            Agent(search, script(), max_steps=0)
        with self.assertRaises(ValueError):
            Agent(search, script()).run(' ')


if __name__ == '__main__':
    unittest.main()
