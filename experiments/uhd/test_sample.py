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
import survey
import tune
from rs_moss.schedule import NAMES, Plan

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
        self.assertTrue(table[1].startswith("A / alice_01\t60\t20\t0\t20\t5/5\t1/1\t"), table)
        self.assertTrue(table[2].startswith("A / bob_02\t7\t7\t13\t7\t0/2\t1/1\t"), table)
        self.assertIn("▶ 20 | 27 | 27 | 1 | 13 | 0 | cutscene 20, standing 7", self.out)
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

    def scenes(self, *kinds):
        return [[dict(path=Path(f"{n}_{k}"), size=(side, side), scene=n, frame=k) for k in range(frames)]
                for n, (side, frames) in enumerate(kinds)]

    def test_scenes_get_even_shares_and_frames_are_spread_out(self):
        scenes = self.scenes((200, 3), (200, 200), (200, 60), (500, 40))
        for seed in range(50):
            out = sample.draw(scenes, 48, .25, 256 ** 2, 512 ** 2, sample.random.Random(seed))
            self.assertEqual(len({i["path"] for i in out}), 48)
            self.assertEqual(Counter(i["scene"] for i in out), {0: 3, 1: 15, 2: 15, 3: 15})
            frames = [i["frame"] for i in out if i["scene"] == 1]
            self.assertTrue(all(j * 200 // 15 <= f < (j + 1) * 200 // 15 for j, f in enumerate(frames)), frames)
        everything = sample.draw(scenes, 999, .25, 256 ** 2, 512 ** 2, sample.random.Random(0))
        self.assertEqual(len({i["path"] for i in everything}), 303)

    def test_a_scene_with_mixed_sizes_is_one_scene(self):
        for wide in (lambda f: f % 2, lambda f: f < 9, lambda f: f > 90):  # Spread out, or all close together.
            scenes = self.scenes((200, 100), (200, 100), (200, 100))
            for i in scenes[0]:
                i["size"] = (300, 300) if wide(i["frame"]) else (200, 200)
            for seed in range(100):
                rng = sample.random.Random(seed)
                out = sample.draw(scenes, 24, .25, 256 ** 2, 512 ** 2, rng)
                self.assertEqual(Counter(i["scene"] for i in out), {0: 8, 1: 8, 2: 8})
                self.assertEqual(len({i["path"] for i in out}), 24)
                self.assertGreaterEqual(sum(i["size"][0] == 300 for i in out), 6)
                self.assertEqual(len({i["scene"] for i in sample.draw(scenes, 3, .25, 256 ** 2, 512 ** 2, rng)}), 3)

    def test_odd_skins_keep_the_count(self):
        rng = sample.random.Random(0)
        for _ in range(400):
            scenes = self.scenes(*((200, rng.randint(1, 30)) for _ in range(rng.randint(1, 6))))
            for i in (i for s in scenes for i in s):
                i["size"] = (rng.choice((200, 300, 500)),) * 2
            count, total = rng.randint(1, 80), sum(map(len, scenes))
            for share, large in ((.25, 256 ** 2), (0, float("inf"))):
                out = sample.draw(scenes, count, share, large, 512 ** 2, rng)
                self.assertEqual(len({i["path"] for i in out}), min(count, total))
                self.assertEqual(len(out), min(count, total))
                many = sum(sample.area(i) > large for s in scenes for i in s)
                self.assertGreaterEqual(sum(sample.area(i) > large for i in out), min(many, sample.math.ceil(len(out) * share)))

    def test_names_from_the_viewer_and_very_large_originals(self):
        for scene, count in (("cutscene_cutscene_char068001_default_loop_1", 6), ("standing_char068001_default_idle", 6)):
            self.add(f"캐릭터_068001_{scene}", (100, 100), count)
            self.add(f"캐릭터_068002_{scene}", (100, 100), count)
        path = self.root / "캐릭터_068001_cutscene_cutscene_char068001_default_loop_2_009.png"
        Image.new("1", (15344, 15704)).save(path)  # 241 megapixels, above Pillow's default limit.
        self.assertEqual(self.run_it("--count", "4", "--group", NAMES), 0)
        self.assertIn("스킨 2개", self.out)
        self.assertNotIn("열 수 없는", self.out)
        self.assertIn(path, self.drawn())

    def test_decomposed_korean_names_match(self):
        for form in ("NFC", "NFD"):
            self.add(sample.unicodedata.normalize(form, f"{form}_01_상호작용"), (300, 300), 20)
        self.assertEqual(self.run_it("--count", "5", "--count-with", "상호작용=9", "--kind", r"_(상호작용)_"), 0)
        self.assertIn("있는 스킨 2개는 9장씩", self.out)
        self.assertIn("▶ 5 | 18 | 18 | 0 | 0 | 0 | 상호작용 18", self.out)

    def test_the_larger_the_likelier_for_the_highest_resolution(self):
        scenes, seen = self.scenes((200, 50), (300, 50), (500, 50), (900, 50)), Counter()
        for seed in range(300):  # Everything is for the highest resolution here.
            seen.update(i["scene"] for i in sample.draw(scenes, 12, 1, 256 ** 2, 512 ** 2, sample.random.Random(seed)))
        self.assertEqual(seen[0], 0)
        self.assertGreater(seen[2], 3 * seen[1])
        self.assertGreater(seen[1], 0)
        self.assertAlmostEqual(seen[3] / seen[2], 1, delta=.2)  # Past the highest resolution size is no use.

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
        with contextlib.redirect_stdout(io.StringIO()):  # The listing of the linked folder itself works too.
            survey.main([str(self.root), "--group", r"/([^/]+?_\d+)_[^/]*$", "--save-groups", str(self.runs / "h.json")])
        self.assertEqual(self.run_it("--group", str(self.runs / "h.json"), "--count", "10"), 0)
        self.assertEqual(len(self.drawn()), 10)

    def test_skins_with_a_kind_get_their_own_number(self):
        (self.root / "extra").mkdir()
        for skin in ("alice_01", "bob_02", "carol_03"):
            self.add(f"{skin}_standing", (100, 200), 3)
            self.add(f"{skin}_cutscene", (100, 200), 40)
        self.add("bob_02_interaction", (400, 400), 40)
        self.add("dan_04_standing", (100, 200), 2)  # No cutscene.
        self.assertEqual(self.run_it("--count", "10", "--count-with", "interaction=30"), 0)
        self.assertEqual([len(self.drawn(s)) for s in ("alice", "bob", "carol", "dan")], [10, 30, 10, 2])
        self.assertIn("'interaction'가 있는 스킨 1개는 30장씩", self.out)
        self.assertIn("▶ 10 | 52 | 52 | 1 | 8 | 0 |", self.out)
        table = (self.runs / "samples.tsv").read_text()
        self.assertIn("bob_02\t83\t30\t0\t30\t8/8", table)
        self.assertIn("dan_04\t2\t2\t8\t", table)
        self.assertEqual(self.run_it("--count", "10", "--count-with", "interaction=100"), 0)
        self.assertIn("bob_02\t83\t83\t17\t", (self.runs / "samples.tsv").read_text())
        self.assertEqual(self.run_it("--count-with", "nothing=30"), 0)
        self.assertIn("⚠ 'nothing'가 있는 스킨 0개", self.out)
        self.assertIn("--count-with nothing=30 --count <장수>", self.out)
        for bad in ("interaction", "interaction=0", "=5", "(=5"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                self.run_it("--count-with", bad)

    def test_file_names_alone_from_drawing_to_the_training_config(self):
        for folder in ("out_3", "out_2"):
            (self.root / folder).mkdir()
        for skin in ("alice_01", "alice_02", "bob_01"):
            self.add(f"out_3/{skin}_cutscene_a", (200, 200), 20)
        self.add("out_2/alice_01_interaction", (400, 400), 20)  # The same skin in another folder.
        top = self.root.parent
        for folder in ("B", "C"):
            (top / folder).mkdir()
            for n in range(5):
                Image.new("RGB", (150, 150)).save(top / folder / f"{398078 + n}.png")
        listing, train = self.runs / "names.json", top / "train"
        for path in top.rglob("*.txt"):
            path.write_bytes(b"\xff\xfe not a caption")
        out = io.StringIO()
        with contextlib.redirect_stdout(out), patch.object(survey, "read_labels", side_effect=AssertionError):
            self.assertEqual(sample.main([str(self.root), "--schedule", SCHEDULE, "--count", "8", "--link", str(train / "A")]), 0)
            for folder in ("B", "C"):
                (train / folder).symlink_to(top / folder)
            code = survey.main([str(train), "--names", "--whole", "B", "--whole", "C", "--schedule", SCHEDULE,
                                "--save-groups", str(listing), "--write"])
        self.assertEqual(code, 0, out.getvalue())
        self.assertIn("스킨 3개", out.getvalue())
        self.assertEqual(Counter(json.loads(listing.read_text()).values()),
                         {"alice_01": 8, "alice_02": 8, "bob_01": 8, "whole B": 5, "whole C": 5})
        self.assertIn(f"--schedule-group {listing}", out.getvalue())
        config = (self.runs / "custom.toml").read_text()
        self.assertEqual(config.count("image_dir"), 4)
        self.assertNotIn(str(self.root) + "/", config)  # Only the drawn images are trained.

    def test_censored_versions_are_skins_of_their_own(self):
        self.add("ann_068001_cutscene_cutscene_char068001_loop_1", (300, 300), 20)
        self.add("ann_068001_c_cutscene_cutscene_char068001_c_loop_1", (300, 300), 20)
        self.add("bob_003393_cutscene_char003393_c_loop_1", (300, 300), 3)
        self.add("bob_01_c_1", (300, 300), 3)  # A scene called c.
        self.assertEqual(self.run_it("--group", NAMES, "--count", "10"), 0)
        self.assertIn("스킨 4개", self.out)
        self.assertIn("검열판(_c) 스킨 1개, 20장. 원래 스킨과 따로 셉니다. 예: ann_068001_c\n", self.out)
        self.assertIn("섞인 이미지 3장", self.out)
        drawn = Counter(Path(f).name.split("_cutscene")[0] for f in json.loads((self.runs / "samples.json").read_text()))
        self.assertEqual((drawn["ann_068001"], drawn["ann_068001_c"]), (10, 10))
        self.assertEqual(self.run_it("--group", r"/([^/]+?_\d+)_[^/]*$", "--count", "10"), 0)
        self.assertIn("섞인 이미지 23장", self.out)

    def test_pictures_sharing_a_caption_link(self):
        self.add("alice_01_cutscene", (300, 300), 2)
        Image.new("RGB", (300, 300)).save(self.root / "alice_01_cutscene_0000.jpg")
        self.assertEqual(self.run_it("--count", "3", "--link", str(self.root.parent / "train")), 0)
        self.assertEqual(len(list((self.root.parent / "train").iterdir())), 5)

    def test_short_skins_are_repeated_up_to_their_number(self):
        self.add("alice_01_cutscene", (300, 300), 30)
        self.add("bob_02_standing", (100, 200), 7)
        self.add("bob_02_cutscene", (400, 400), 1)
        self.add("carol_03_interaction", (400, 400), 9)
        train, listing = self.root.parent / "train", self.runs / "g.json"
        options = ("--group", NAMES, "--count", "20", "--count-with", "interaction=30", "--repeat-short")
        self.assertEqual(self.run_it(*options, "--link", str(train / "A")), 0)
        self.assertIn("▶ 20 | 70 | 37 | 2 | 33 |", self.out)
        self.assertIn("반복해서 채운 스킨 2개, 늘어난 스텝 33. 1에포크 스텝 70", self.out)
        self.assertNotIn("구도와 포즈", self.out)
        rows = [line.split("\t") for line in (self.runs / "samples.tsv").read_text().splitlines()[1:]]
        self.assertEqual([r[1:5] for r in rows], [["30", "20", "0", "20"], ["8", "8", "12", "20"], ["9", "9", "21", "30"]])
        self.assertIn(rows[1][5], ("2/5", "3/5"))  # Repeats of the only large picture count.
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(survey.main([str(train), "--names", "--schedule", SCHEDULE, "--save-groups", str(listing), "--write"]), 0)
        self.assertIn("고른 묶음: 3개", out.getvalue())
        images, _ = tune.scan(self.runs / "custom.toml")
        steps = Counter()
        for i in images:
            steps[json.loads(listing.read_text())[str(i["path"])]] += i["repeats"]
        self.assertEqual(steps, {"alice_01": 20, "bob_02": 20, "carol_03": 30})
        self.assertEqual({i["repeats"] for i in images if i["path"].name.startswith("carol")}, {3, 4})
        self.assertEqual(len({i["path"].name for i in images}), 37)  # Every picture is linked, and cached, once.
        plan = Plan(SCHEDULE, 1, 42, "size", str(listing))
        plan.arrange({str(i["path"]): (i["repeats"], i["size"]) for i in images})
        best = Counter(Path(path).name.split("_")[0] for n, (path, _) in enumerate(plan.items) if plan.entry(0, n) == 1)
        self.assertLessEqual(abs(best["bob"] - 5), 1)
        self.assertEqual(sum(plan.entry(0, n) == 1 for n in range(70)), 17)

    def test_many_repeats_are_warned_about_and_folders_must_not_split_skins(self):
        self.add("alice_01_cutscene", (300, 300), 2)
        self.assertEqual(self.run_it("--group", NAMES, "--count", "20", "--repeat-short"), 0)
        self.assertIn("5번 이상 반복하는 스킨 1개", self.out)
        self.assertIn("alice_01 10번", self.out)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.run_it("--count", "20", "--repeat-short")

    def test_a_missing_scene_is_named_and_unknown_skins_stop(self):
        for scene in ("cutscene_a", "cutscene_b", "cutscene_c", "cutscene_d", "standing"):
            self.add(f"alice_01_{scene}", (100, 200), 1 if scene == "standing" else 20)
        self.assertEqual(self.run_it("--count", "5"), 0)
        self.assertIn("▶ 5 | 5 | 5 | 0 | 0 | 0 | cutscene 4, standing 1", self.out)
        self.assertNotIn("안 뽑힌", self.out)
        self.assertEqual(self.run_it("--count", "3"), 0)
        self.assertIn("한 장도 안 뽑힌 장면이 있는 스킨 1개", self.out)
        self.add("poster", (100, 100), 1)
        self.assertEqual(self.run_it(), 2)
        self.assertIn("poster_0000.png", self.out)


if __name__ == "__main__":
    unittest.main()
