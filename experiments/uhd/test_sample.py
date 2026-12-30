"""CPU tests for sample.py. Images are tiny and stand in for large ones through a small --schedule."""
from collections import Counter
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import sample
from rs_moss.schedule import Plan

GROUP = r"^(.+?_\d+)_"
SCHEDULE = "256:75%,512:25%"


class SampleTests(unittest.TestCase):
    def setUp(self):
        top = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root, self.runs = top / "A", top / "runs"
        self.root.mkdir()
        self.enterContext(patch.dict(os.environ, MOSS_RUNS=str(self.runs)))

    def add(self, name, size, count):
        for n in range(count):
            path = self.root / f"{name}_{n:04d}.png"
            Image.new("RGB", size).save(path)
            path.with_suffix(".txt").write_text("nin8, smile")

    def run_it(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = sample.main([str(self.root), "--group", GROUP, "--schedule", SCHEDULE, *argv])
        self.out = out.getvalue()
        return code

    def drawn(self, skin=""):
        return [Path(p) for p in json.loads((self.runs / "samples.json").read_text()) if Path(p).stem.startswith(skin)]

    def test_counts_and_missing_images(self):
        self.add("alice_01_cutscene", (300, 300), 60)
        self.add("bob_02_standing", (100, 200), 7)
        self.assertEqual(self.run_it("--count", "20"), 0)
        self.assertEqual((len(self.drawn("alice")), len(self.drawn("bob"))), (20, 7))
        table = (self.runs / "samples.tsv").read_text().splitlines()
        self.assertTrue(table[1].startswith("A / alice_01\t60\t20\t0\t5/5"), table)
        self.assertTrue(table[2].startswith("A / bob_02\t7\t7\t13\t0/2"), table)
        self.assertIn("▶ 20 | 27 | 1 | 13", self.out)
        self.assertIn("모자란 스킨 1개", self.out)

    def test_the_highest_resolution_gets_the_large_originals(self):
        self.add("cat_01_standing", (100, 200), 80)
        self.add("cat_01_cutscene", (300, 300), 10)
        self.add("cat_01_interaction", (500, 500), 10)
        for count in (4, 20, 40):
            for seed in "123":
                self.assertEqual(self.run_it("--count", str(count), "--seed", seed), 0)
                sizes = {}
                for path in self.drawn():
                    with Image.open(path) as image:
                        sizes[str(path)] = 1, image.size
                self.assertEqual(len(sizes), count)
                plan = Plan(SCHEDULE, 1, 0, "size", GROUP)
                plan.arrange(sizes)
                top = [plan.items[i][0] for i in range(count) if plan.entry(0, i) == 1]
                self.assertEqual(len(top), count // 4)
                self.assertFalse([p for p in top if "standing" in p])

    def test_larger_is_likelier_high_and_less_likely_low(self):
        images = [dict(path=Path(f"{n}"), size=(s, s)) for n, s in enumerate([200] * 40 + [300] * 40 + [500] * 40)]
        high, low = Counter(), Counter()
        for seed in range(400):
            rng = sample.random.Random(seed)
            for i in images:
                i["luck"] = 1 - rng.random(), 1 - rng.random()
            out = sample.draw(images, 24, .25, 256 ** 2, 512 ** 2)
            high.update(i["size"][0] for i in out[:6])
            low.update(i["size"][0] for i in out[6:])
        self.assertEqual(high[200], 0)
        self.assertAlmostEqual(high[500] / high[300], 25 / 9, delta=.4)
        self.assertGreater(low[200], low[300])
        self.assertGreater(low[300], low[500])
        # Losing the first draw must not count against an image in the second one.
        few = [i for i in images if i["size"][0] == 500][:6] + images[:40]
        seen = 0
        for seed in range(2000):
            rng = sample.random.Random(seed)
            for i in few:
                i["luck"] = 1 - rng.random(), 1 - rng.random()
            seen += sum(i["size"][0] == 500 for i in sample.draw(few, 4, .25, 256 ** 2, 512 ** 2)[1:])
        self.assertAlmostEqual(seen / 2000, 3 * 5 * .262 / (5 * .262 + 40), delta=.03)

    def test_seed_repeats_and_changes_the_draw(self):
        self.add("alice_01_cutscene", (300, 300), 60)
        draws = []
        for seed in ("1", "1", "2"):
            self.assertEqual(self.run_it("--count", "20", "--seed", seed), 0)
            draws.append(self.drawn())
        self.assertEqual(draws[0], draws[1])
        self.assertNotEqual(draws[0], draws[2])

    def test_links_leave_the_originals_alone(self):
        self.add("alice_01_cutscene", (300, 300), 9)
        before, train = sorted(self.root.iterdir()), self.root.parent / "train"
        self.assertEqual(self.run_it("--count", "4", "--link", str(train)), 0)
        links = sorted(train.glob("*.png"))
        self.assertEqual(len(links), 4)
        self.assertTrue(all(f.is_symlink() and f.with_suffix(".txt").is_file() for f in links))
        self.assertEqual(sorted(self.root.iterdir()), before)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.run_it("--count", "4", "--link", str(train))

    def test_one_skin_in_two_folders_and_a_linked_data_set(self):
        for folder in ("o2", "o3"):
            (self.root / folder).mkdir()
            self.add(f"{folder}/alice_01_cutscene_{folder}", (300, 300), 12)
        self.assertEqual(self.run_it("--count", "10"), 0)
        self.assertEqual(len(self.drawn()), 20)
        self.assertIn("폴더마다 따로 뽑습니다: alice_01", self.out)
        parent = self.root.parent / "all"
        parent.mkdir()
        (parent / "A").symlink_to(self.root)
        table = {str(parent / "A" / p.relative_to(self.root)): "alice 01" for p in self.root.rglob("*.png")}
        listing = self.runs / "g.json"
        listing.write_text(json.dumps(table))
        self.root = parent / "A"
        self.assertEqual(self.run_it("--group", str(listing), "--count", "10"), 0)
        self.assertEqual(len(self.drawn()), 10)
        self.assertNotIn("폴더마다", self.out)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.run_it("--count", "4", "--link", str(self.root.resolve() / "o2" / "new"))

    def test_pictures_sharing_a_caption_link(self):
        self.add("alice_01_cutscene", (300, 300), 2)
        Image.new("RGB", (300, 300)).save(self.root / "alice_01_cutscene_0000.jpg")
        self.assertEqual(self.run_it("--count", "3", "--link", str(self.root.parent / "train")), 0)
        self.assertEqual(len(list((self.root.parent / "train").iterdir())), 5)

    def test_a_kind_nobody_drew_is_named_and_unknown_skins_stop(self):
        self.add("alice_01_cutscene", (300, 300), 90)
        self.add("alice_01_standing", (100, 200), 1)
        lost = 0
        for seed in range(5):
            self.assertEqual(self.run_it("--count", "4", "--seed", str(seed)), 0)
            missing = not any("standing" in p.stem for p in self.drawn())
            self.assertEqual("한 장도 안 뽑힌 스킨 1개" in self.out, missing)
            lost += missing
        self.assertGreater(lost, 0)
        self.add("poster", (100, 100), 1)
        self.assertEqual(self.run_it(), 2)
        self.assertIn("poster_0000.png", self.out)


if __name__ == "__main__":
    unittest.main()
