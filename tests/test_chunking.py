import unittest

from docchat.pdf import PageText, chunk_pages, chunk_pages_sentences


def page(text, number=1, status='text'):
    return PageText(number, text, status)


TEXT = ('Shipping is free for orders over fifty dollars. '
        'Refunds take five business days and need the original receipt. '
        'The dropout rate Pdrop = 0.1 applies to every layer! Does it?')


class SentenceChunkTests(unittest.TestCase):
    def test_offsets_slice_back_to_the_text(self):
        for chunk in chunk_pages_sentences([page(TEXT)], target=60):
            self.assertEqual(TEXT[chunk.start:chunk.end], chunk.text)

    def test_a_sentence_is_never_cut_in_half(self):
        chunks = chunk_pages_sentences([page(TEXT)], target=60, overlap_sentences=0)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            body = chunk.text.strip()
            self.assertTrue(TEXT.strip().startswith(body) or body in TEXT)
            self.assertIn(body[-1], '.!?', 'chunk ends mid-sentence: %r' % body)

    def test_decimals_stay_with_their_number(self):
        chunks = chunk_pages_sentences([page(TEXT)], target=45, overlap_sentences=0)
        self.assertTrue(any('Pdrop = 0.1' in c.text for c in chunks))

    def test_no_text_is_lost_without_overlap(self):
        chunks = chunk_pages_sentences([page(TEXT)], target=50, overlap_sentences=0)
        self.assertEqual(''.join(c.text for c in chunks).replace(' ', ''),
                         TEXT.replace(' ', ''))

    def test_overlap_repeats_the_last_sentence(self):
        plain = chunk_pages_sentences([page(TEXT)], target=60, overlap_sentences=0)
        overlapped = chunk_pages_sentences([page(TEXT)], target=60, overlap_sentences=1)
        last = plain[0].text.strip()
        self.assertTrue(overlapped[1].text.strip().startswith(last))
        self.assertEqual(overlapped[0].text, plain[0].text)

    def test_short_page_is_one_chunk(self):
        chunks = chunk_pages_sentences([page('One short line.')], target=300)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, 'One short line.')

    def test_a_very_long_sentence_is_split_at_whitespace(self):
        long_sentence = ('word ' * 200).strip() + '.'
        chunks = chunk_pages_sentences([page(long_sentence)], target=100, hard_max=120)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.text), 121)
            self.assertEqual(long_sentence[chunk.start:chunk.end], chunk.text)
        self.assertNotIn('  ', ''.join(c.text for c in chunks))

    def test_skips_pages_without_text(self):
        self.assertEqual(chunk_pages_sentences([page('ignored', status='no_text')]), [])

    def test_pages_are_never_merged(self):
        chunks = chunk_pages_sentences([page('First page line.', 1), page('Second page line.', 2)],
                                       target=1000)
        self.assertEqual([c.page for c in chunks], [1, 2])

    def test_validation(self):
        with self.assertRaises(ValueError):
            chunk_pages_sentences([], target=0)
        with self.assertRaises(ValueError):
            chunk_pages_sentences([], target=100, hard_max=0)
        with self.assertRaises(ValueError):
            chunk_pages_sentences([], target=100, overlap_sentences=6)
        with self.assertRaises(ValueError):
            chunk_pages_sentences([], target=100, overlap_sentences=True)

    def test_character_chunker_still_available(self):
        chunks = chunk_pages([page(TEXT)], size=40, overlap=10)
        self.assertGreater(len(chunks), len(chunk_pages_sentences([page(TEXT)], target=300)))


if __name__ == '__main__':
    unittest.main()
