import hashlib
import unittest

from prepare_saria_dialogue import normalize, parse_script, select_dialogues, workload


class DialoguePreparationTests(unittest.TestCase):
    def fixture(self):
        return (b'<title>Ocarina of Time NTSC ENG</title><td>Ignore</td>'
                b'<div class="entry-content"><table><tr><td>Hello&nbsp;'
                b'<span>traveler.</span><br />Come inside.</td></tr>'
                b'<tr><td>Will you help?<br>Yes<br>No</td></tr></table></div>'
                b'<td>Outside article</td>')

    def selection(self, cells):
        return dict(source_message_count=len(cells), dialogues=[dict(
            id='invented-001', source_cell_index=1,
            source_text_sha256=hashlib.sha256(normalize(cells[1]).encode()).hexdigest(),
            choice_labels=['Yes', 'No'])])

    def test_article_boundaries_entities_and_formatting(self):
        cells = parse_script(self.fixture())
        self.assertEqual(len(cells), 2)
        self.assertEqual(normalize(cells[0]), 'Hello traveler. Come inside.')

    def test_selection_binds_source_and_preserves_fixed_choices(self):
        cells = parse_script(self.fixture())
        selected = select_dialogues(cells, self.selection(cells))
        self.assertEqual(selected[0]['original_dialogue'], 'Will you help?')
        self.assertEqual(selected[0]['choice_labels'], ['Yes', 'No'])
        cases = workload(selected)
        self.assertEqual([c['target_tone'] for c in cases['cases']], ['angry', 'sad'])
        self.assertTrue(all(c['expected_output'] is None for c in cases['cases']))
        self.assertFalse(cases['heldout'])
        self.assertNotIn('Yes\nNo', cases['cases'][0]['prompt'])

    def test_changed_source_is_rejected(self):
        cells = parse_script(self.fixture())
        selection = self.selection(cells)
        cells[1] = 'Different text Yes No'
        with self.assertRaisesRegex(ValueError, 'source text changed'):
            select_dialogues(cells, selection)

    def test_duplicate_source_and_incorrect_choices_are_rejected(self):
        cells = parse_script(self.fixture())
        selection = self.selection(cells)
        selection['dialogues'].append(selection['dialogues'][0].copy())
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            select_dialogues(cells, selection)
        selection['dialogues'] = selection['dialogues'][:1]
        selection['dialogues'][0]['choice_labels'] = ['Accept', 'Refuse']
        with self.assertRaisesRegex(ValueError, 'Choice labels'):
            select_dialogues(cells, selection)

    def test_corrupt_and_non_script_pages_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'not the documented'):
            parse_script(b'<html>Account suspended</html>')
        with self.assertRaisesRegex(ValueError, 'corrupt'):
            parse_script(self.fixture().replace(b'traveler.', b'&#65533;'))


if __name__ == '__main__':
    unittest.main()
