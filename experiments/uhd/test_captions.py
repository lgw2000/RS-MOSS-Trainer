"""CPU tests for --code-first. check_midrun.py runs it through the real text caches of sd-scripts."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from rs_moss.captions import bind, code_first, count, has_code, read


class CaptionTests(unittest.TestCase):
    def test_order(self):
        for before, after in (
                ("artist, ann, 003393, 1girl, hat (red), 2024", "artist, 003393, ann, 1girl, hat (red), 2024"),
                ("artist, ann, 1girl, hat, 003393", "artist, 003393, ann, 1girl, hat"),
                ("003393, artist, ann, hat", "artist, 003393, ann, hat"),
                ("artist, ann, 003393_c, 1girl", "artist, 003393_c, ann, 1girl"),
                ("artist, ann, 003393 c, 1girl", "artist, 003393 c, ann, 1girl"),
                ("artist,ann b (c),068001", "artist,068001,ann b (c)"),
                ("artist, ann, hat, 003393, 068001", "artist, 003393, ann, hat, 068001"),
                ("artist, ann , 003393\nb, c", "artist, 003393 , ann\nb, c"),
                ("a, b\n----\na, d, 003393", "a, b\n----\na, 003393, d")):
            self.assertEqual(code_first(before), after)
            self.assertEqual(code_first(after), after)
            self.assertEqual(sorted(before), sorted(after))

    def test_others_stay(self):
        for text in ("", "ann", "003393", "ann, 1girl, hat", "artist, 003393, ann", "artist, ann, 2024, hat", "artist, ann, 12345, hat",
                     "artist, ann, 1234567, hat", "artist, ann, 003393x, hat", "artist, ann, 003393 views", "artist, ann 003393, hat", "a, , b"):
            self.assertEqual(code_first(text), text)

    def test_count(self):
        texts = ["a, b, 003393", "a, 003393, b", "x, b, hat, 003393", "b, hat", None]
        self.assertEqual(count(texts), dict(coded=3, moved=2, artist=2))
        group = lambda *texts: SimpleNamespace(datasets=[SimpleNamespace(
            image_data={i: SimpleNamespace(absolute_path=i, caption=t) for i, t in enumerate(texts)})])
        bind(group(*texts))
        bind(group("a, 003393, b"))  # Already in order.
        with self.assertRaises(ValueError):
            bind(group("b, hat", None))

    def test_only_the_first_line_counts(self):
        with TemporaryDirectory() as folder:
            path = Path(folder, "a.txt")
            self.assertFalse(has_code(path))
            self.assertIsNone(read(path))
            for bad in (b"", "a, 가".encode("cp949")):  # sd-scripts stops at both.
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    read(path)
            path.write_text("\na, b, 003393")
            self.assertEqual(read(path), "")
            path.write_text("a, b\nc, 003393\n")
            self.assertFalse(has_code(path))
            path.write_text("a, b, 003393\n")
            self.assertTrue(has_code(path))


if __name__ == "__main__":
    unittest.main()
