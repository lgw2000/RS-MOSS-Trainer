"""CPU tests for --code-first. check_midrun.py runs it through the real text caches of sd-scripts."""
from types import SimpleNamespace
import unittest

from rs_moss.captions import bind, code_first


class CaptionTests(unittest.TestCase):
    def test_order(self):
        for before, after in (
                ("artist, ann, 003393, 1girl, hat (red), 2024", "artist, 003393, ann, 1girl, hat (red), 2024"),
                ("artist,ann b (c),068001", "artist,068001,ann b (c)"),
                ("artist, ann , 003393\nb, c, 12345", "artist, 003393 , ann\nb, c, 12345")):
            self.assertEqual(code_first(before), after)
            self.assertEqual(code_first(after), after)
            self.assertEqual(sorted(before), sorted(after))

    def test_others_stay(self):
        for text in ("", "ann", "ann, 1girl, hat", "artist, ann, 1girl, 003393", "artist, 003393, ann", "artist, 12345, 67890, hat",
                     "artist, ann, 12, hat", "artist, ann, 2024, hat", "artist, ann, 003393x", "artist, , 003393, hat", "a, b\n003393, c"):
            self.assertEqual(code_first(text), text)

    def test_nothing_to_change_is_refused(self):
        group = lambda *texts: SimpleNamespace(datasets=[SimpleNamespace(
            image_data={i: SimpleNamespace(absolute_path=i, caption=t) for i, t in enumerate(texts)})])
        bind(group("a, b, 003393", "b, hat", None))
        with self.assertRaises(ValueError):
            bind(group("b, hat", None))


if __name__ == "__main__":
    unittest.main()
