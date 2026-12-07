import unittest

from dream_editor_backend import bucket_for, check_edit_response, make_dialogue_edit_request, make_edit_request, origin_counts, origin_probabilities, transfer_tables


class TokenizerStub:
    all_special_ids = [99]

    def encode(self, text, add_special_tokens=False):
        return list(range(1, len(text.split()) + 1))

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return '<user>' + messages[0]['content'] + '<assistant>'


class DreamEditorTests(unittest.TestCase):
    def test_dialogue_profile_uses_stochastic_origin_and_official_template(self):
        request = make_dialogue_edit_request(TokenizerStub(), 'one two three', 'Edit tone.', steps=16)
        self.assertEqual((request['temperature'], request['top_p'], request['sampling_alg'], request['seed']),
                         (.6, .95, 'origin', 11))
        self.assertEqual(request['prompt_format'], 'rendered-instruct-template')
        self.assertEqual(request['prompt'], '<user>Edit tone.<assistant>')

    def test_origin_completes_last_step_and_replays_seeded_transfers(self):
        self.assertEqual(origin_counts([2, 5, 11], [0, 0, 1], 9), [0, 0, 3])
        self.assertEqual(origin_counts([2, 5, 11], [1, 1, 1], 9), [3, 0, 0])
        probabilities = origin_probabilities((24,))['24']
        counts = origin_counts(list(range(96)), probabilities, 11)
        self.assertEqual(sum(counts), 96)
        self.assertEqual(counts, origin_counts(list(range(96)), probabilities, 11))

    def test_empty_visible_output_is_not_a_usable_edit(self):
        with self.assertRaisesRegex(ValueError, 'empty visible'):
            check_edit_response({}, {'content': ''}, {151643})

    def test_bucket_growth_and_boundaries(self):
        self.assertEqual([bucket_for(n) for n in (1, 6, 8, 11, 25, 40, 62)],
                         [16, 16, 32, 32, 64, 64, 96])
        for value in (0, -1, True, 1.5, 100):
            with self.assertRaises(ValueError):
                bucket_for(value)

    def test_explicit_protected_ranges_and_bucket(self):
        result = make_edit_request(TokenizerStub(), 'one two three four', 'Change tone.',
                                   protected_ranges=((0, 1), (3, 4)), steps=24)
        self.assertEqual(result['n_predict'], 16)
        self.assertEqual(result['steps'], 24)
        self.assertEqual(result['edit']['editable_mask'], [False, True, True, False])
        for ranges in (((0, 5),), ((-1, 2),), ((True, 3),)):
            with self.assertRaises(ValueError):
                make_edit_request(TokenizerStub(), 'one two', 'Edit.', protected_ranges=ranges)

    def test_editable_schedule_including_noop(self):
        table = transfer_tables(buckets=(16,), passes=(16, 24))
        self.assertEqual(table['0']['24'], [0] * 24)
        self.assertEqual(len(table['7']['24']), 24)
        self.assertEqual(sum(table['7']['24']), 7)
        self.assertEqual(sum(table['16']['24']), 16)
        self.assertTrue(all(type(n) is int and n >= 0 for n in table['7']['24']))
        with self.assertRaises(ValueError):
            transfer_tables(passes=(16, 16))


if __name__ == '__main__':
    unittest.main()
