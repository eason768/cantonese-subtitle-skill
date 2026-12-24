"""Regression checks for Cantonese/English mixed transcription."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

workbench = Path(__file__).resolve().parents[1]/'workbench'
if not workbench.is_dir():
    workbench = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(workbench))
from subtitle import romanize, cue


class RomanizationTests(unittest.TestCase):
    def test_mixed_sentence_with_punctuation(self):
        self.assertEqual(romanize('得啦，得啦，sorry咯'),
                         'dak1 laa1 dak1 laa1 so1 li4 lok6')
        self.assertEqual(romanize('得啦，得啦，'), 'dak1 laa1 dak1 laa1')

    def test_known_english_and_particle_rules_remain_unchanged(self):
        self.assertEqual(romanize('佢話OK啦'), 'keoi5 waa6 o1 ke1 laa1')
        self.assertEqual(romanize('你嘅㗎'), 'nei5 ge3 gaa3')
        self.assertEqual(romanize('點解嘅？sorry'), 'dim2 gaai2 ge2 so1 li4')
        self.assertEqual(romanize('嘅啫'), 'ge3 ze1')

    def test_unknown_character_and_english_are_not_lost(self):
        self.assertEqual(romanize('𠮷得啦，foo'), '𠮷 dak1 laa1 foo')
        self.assertEqual(romanize('我愛𠮷野家'), 'ngo5 oi3 𠮷 je5 gaa1')

    def test_cue_generation_uses_corrected_conversion(self):
        self.assertEqual(cue('得啦，得啦，sorry咯', 0, 2)['jyutping'],
                         'dak1 laa1 dak1 laa1 so1 li4 lok6')

    def test_empty_reading_and_partially_unrecognized_han(self):
        import pycantonese
        def fake(text):
            table = {'好㐀': [('好㐀', '')], '好': [('好', 'hou2')], '㐀': [('㐀', None)]}
            return table[text]
        with patch.object(pycantonese, 'characters_to_jyutping', fake):
            self.assertEqual(romanize('好㐀'), 'hou2 㐀')


if __name__ == '__main__':
    unittest.main()
