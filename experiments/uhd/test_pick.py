"""CPU tests for pick.py on made-up skins with scenes, repeated frames and missing kinds."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import pick
import survey
from rs_moss.schedule import Plan

GROUP = r"^(.+?_\d+)_"
SCHEDULE = "256:75%,512:25%"  # Small stand-ins: only originals above 256 x 256 gain from the high resolution.


class PickTests(unittest.TestCase):
    def setUp(self):
        top = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root, self.runs = top / "A", top / "runs"
        self.root.mkdir()
        self.enterContext(patch.dict(os.environ, MOSS_RUNS=str(self.runs)))
        self.rng = np.random.default_rng(0)

    def scene(self, name, size, looks, frames):
        """looks: clearly different pictures. frames: nearly equal copies of each."""
        for k in range(looks):
            picture = self.rng.integers(0, 256, (12, 12, 3), dtype=np.uint8)
            for n in range(frames):
                path = self.root / f"{name}_{k * frames + n:04d}.png"
                Image.fromarray(np.clip(picture.astype(int) + n % 2, 0, 255).astype(np.uint8)).resize(size, 0).save(path)
                path.with_suffix(".txt").write_text("nin8, " + ", ".join(name.split("_")[:2]) + ", smile")

    def build(self):
        self.scene("alice_01_standing", (100, 200), 3, 1)
        self.scene("alice_01_cutscene_a", (300, 300), 2, 30)
        self.scene("alice_01_cutscene_b", (300, 300), 1, 5)
        self.scene("alice_01_interaction", (400, 400), 4, 10)
        self.scene("bob_02_standing", (100, 200), 9, 1)  # No interaction, few large originals.
        self.scene("bob_02_cutscene_a", (300, 300), 1, 3)

    def pick(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = pick.main([str(self.root), "--group", GROUP, "--schedule", SCHEDULE, *argv])
        self.out = out.getvalue()
        return code

    def chosen(self, skin):
        return [Path(p).stem for p in json.loads((self.runs / "picks.json").read_text()) if Path(p).stem.startswith(skin)]

    def test_repeats_are_left_out(self):
        self.build()
        self.assertEqual(self.pick("--cap", "100"), 0)
        # 3 standing, 2 + 1 cutscene and 4 interaction looks. 9 + 1 for bob.
        self.assertEqual((len(self.chosen("alice")), len(self.chosen("bob"))), (10, 10))
        self.assertEqual(self.pick("--cap", "100", "--level", "0"), 0)
        self.assertEqual((len(self.chosen("alice")), len(self.chosen("bob"))), (100, 12))

    def test_small_limit_keeps_every_scene_and_kind(self):
        self.build()
        self.assertEqual(self.pick("--cap", "4"), 0)
        names = self.chosen("alice")
        for scene in ("standing", "cutscene_a", "cutscene_b", "interaction"):
            self.assertEqual(sum(scene in n for n in names), 1, names)

    def test_large_changes_come_before_repeats(self):
        self.build()
        self.assertEqual(self.pick("--cap", "10", "--level", "0"), 0)
        self.assertEqual(len({(n[:-5], int(n[-4:]) // (30 if "cutscene_a" in n else 10 if "inter" in n else 1 if "stand" in n else 5))
                              for n in self.chosen("alice")}), 10)

    def test_a_quarter_is_large_and_the_schedule_uses_it(self):
        self.scene("cat_01_standing", (100, 200), 30, 1)
        self.scene("cat_01_aside", (90, 200), 30, 1)
        self.scene("cat_01_cutscene_a", (300, 300), 12, 1)
        for cap in (4, 8, 20, 40):
            with self.subTest(cap):
                self.assertEqual(self.pick("--cap", str(cap)), 0)
                picked = [self.root / f"{n}.png" for n in self.chosen("cat")]
                self.assertEqual(len(picked), cap)
                plan = Plan(SCHEDULE, 1, 0, "size", GROUP)
                sizes = {}
                for path in picked:
                    with Image.open(path) as image:
                        sizes[str(path)] = 1, image.size
                plan.arrange(sizes)
                top = [plan.items[i][0] for i in range(len(plan)) if plan.entry(0, i) == 1]
                self.assertEqual(len(top), cap // 4)
                self.assertTrue(all("cutscene" in p for p in top))
        self.assertNotIn("모자란 스킨", self.out)

    def test_skins_short_of_large_originals_are_named(self):
        self.build()
        self.assertEqual(self.pick("--cap", "10"), 0)
        self.assertIn("모자란 스킨 1개", self.out)  # Bob has one large look for 2.5 turns.
        table = (self.runs / "picks.tsv").read_text().splitlines()
        self.assertEqual(len(table), 3)
        self.assertIn("1.0/2.5", table[2])
        self.assertIn("cutscene 1/3, standing 9/9", table[2])

    def test_scores_are_reused(self):
        self.build()
        self.assertEqual(self.pick(), 0)
        self.assertIn("6개 중 6개", self.out)
        self.assertIn("* ", self.out)
        with patch.object(pick, "thumb", side_effect=AssertionError):
            self.assertEqual(self.pick("--cap", "5"), 0)
        first = self.chosen("alice")
        (self.root / "alice_01_cutscene_b_0004.png").unlink()  # Only that scene is read again.
        self.assertEqual(self.pick("--cap", "5"), 0)
        self.assertIn("6개 중 1개", self.out)
        self.assertEqual(self.chosen("alice"), first)

    def test_links_leave_the_originals_alone(self):
        self.build()
        before = sorted(self.root.iterdir())
        train = self.root.parent / "train"
        self.assertEqual(self.pick("--cap", "6", "--link", str(train / "A")), 0)
        links = sorted((train / "A").glob("*.png"))
        self.assertEqual(len(links), 12)
        self.assertTrue(all(f.is_symlink() and f.with_suffix(".txt").is_file() for f in links))
        self.assertEqual(sorted(self.root.iterdir()), before)
        for bad in (train / "A", self.root / "new"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                self.pick("--cap", "6", "--link", str(bad))
        # Another data set joins by a folder link, and survey.py reads both.
        other = self.root.parent / "C"
        other.mkdir()
        Image.new("RGB", (99, 99)).save(other / "x.png")
        (other / "x.txt").write_text("carol, smile")
        (train / "C").symlink_to(other)
        (other / "loop").symlink_to(other)
        groups = self.runs / "groups.json"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(survey.main([str(train), "--captions", "--whole", "C", "--save-groups", str(groups)]), 0)
        table = json.loads(groups.read_text())
        self.assertEqual(len(table), 13)
        self.assertEqual(table[str(train / "C/x.png")], "whole C")
        self.assertEqual(set(table) - {str(train / "C/x.png")}, {str(f) for f in links})

    def test_captions_never_matter(self):
        self.build()
        self.assertEqual(self.pick("--cap", "6"), 0)
        first = (self.runs / "picks.json").read_text()
        self.assertIn("120장 중 12장. 빠진 이유: 거의 같은 프레임(차이 1.2% 미만) 100장, 상한을 넘음 8장", self.out)
        for n, path in enumerate(sorted(self.root.glob("*.txt"))):
            path.write_text(f"any, tag, {n}") if n % 2 else path.unlink()
        self.assertEqual(self.pick("--cap", "6"), 0)
        self.assertEqual((self.runs / "picks.json").read_text(), first)

    def test_unknown_names_stop(self):
        self.build()
        self.scene("poster", (100, 100), 1, 1)
        self.assertEqual(self.pick(), 2)
        self.assertIn("poster_0000.png", self.out)


if __name__ == "__main__":
    unittest.main()
