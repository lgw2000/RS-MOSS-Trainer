"""CPU tests for survey.py on the folder layouts people use."""
from concurrent.futures import ThreadPoolExecutor
import contextlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import tomllib
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import survey
from rs_moss.schedule import Plan, grouping

KINDS = {"standing": [(30, 45), (31, 45)], "cutscene": [(77, 43)], "interaction": [(80, 80)]}
SKINS = [(who, skin) for who in ("alice", "bob") for skin in ("base", "summer", "school")]


class SurveyTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve() / "내 그림 (1)"
        self.runs = self.root.parent / "runs"
        self.enterContext(patch.dict(os.environ, MOSS_RUNS=str(self.runs)))

    def build(self, name):
        """name(who, skin, kind, number) gives each path. Returns the true skins."""
        truth = {}
        for who, skin in SKINS:
            for kind, sizes in KINDS.items():
                for k, size in enumerate(sizes):
                    path = self.root / name(who, skin, kind, k)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    Image.new("RGB", size).save(path)
                    path.with_suffix(".txt").write_text("a")
                    truth.setdefault((who, skin), set()).add(path)
        return {frozenset(v) for v in truth.values()}

    def run_survey(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = survey.main([str(self.root), *argv])
        self.out = out.getvalue()
        return code

    def test_layouts(self):
        layouts = {
            "skin folders": lambda w, s, k, n: f"{w}/{s}/{k}{n}.png",
            "kind below skin": lambda w, s, k, n: f"{w}/{s}/{k}/{n}.png",
            "one folder": lambda w, s, k, n: f"{w}_{s}_{k}_{n}.png",
            "numbers on some": lambda w, s, k, n: f"{w}_{s}_{k}" + (f"_{n + 1:02d}" if k == "standing" else "") + ".png",
            "no separators": lambda w, s, k, n: f"{w.title()}{s.title()} {k.title()}{n}.png",
            "spaces": lambda w, s, k, n: f"{w} ({s} dress)-{k} {n}.png",
            "numbered only": lambda w, s, k, n: f"{w}_{s}{list(KINDS).index(k) * 2 + n}.png",
            "frames": lambda w, s, k, n: f"{w}_{SKINS.index((w, s)):02d}_{k}_{n:04d}.png",
            "character folders": lambda w, s, k, n: f"{w}/{s}-{k}-{n}.png",
            "kind folders": lambda w, s, k, n: f"{k}/{w}_{s}_{n}.png",
            "kind first": lambda w, s, k, n: f"{k}/{w}/{s}_{n}.png",
        }
        for title, name in layouts.items():
            with self.subTest(title):
                self.root = self.root.parent / title
                truth = self.build(name)
                self.assertEqual(self.run_survey(), 0)
                listed = [m[1] for m in re.finditer(r"--group '(.+)'\n", self.out)]
                images = [dict(path=p, size=Image.open(p).size) for p in self.root.rglob("*.png")]
                match = [p for p in listed if {frozenset(i["path"] for i in g) for g in survey.group(images, p)[0].values()} == truth]
                if title == "kind first":  # Too unusual to guess. The regex is still possible.
                    match = [r"/([^/]+)/([^/_]+)_[^/]*$"]
                self.assertTrue(match, self.out)
                self.assertEqual(self.run_survey("--group", match[0]), 0, self.out)
                self.assertIn("고른 묶음: 6개. 장수별 묶음 수: 4장 6개", self.out)
                # The trainer groups them the same way and picks the interaction of every skin.
                plan = Plan("2560:3,3072:1", 1, 42, "size", match[0])
                plan.arrange({str(i["path"]): (1, i["size"]) for i in images})
                self.assertEqual({Image.open(p).size for p in plan.used(1)}, {(80, 80)})
                self.assertEqual(len(plan.used(1)), 6)

    def test_report_and_config(self):
        self.build(lambda w, s, k, n: f"{w}/{s}/{k}{n}.png")
        extra = self.root / "alice/base"
        (extra / "broken.png").write_text("x")
        Image.new("RGBA", (9, 9)).save(extra / "clear.png")
        (self.root / ".cache").mkdir()
        Image.new("RGB", (9, 9)).save(self.root / ".cache/hidden.png")
        self.assertEqual(self.run_survey(), 0)
        for text in ("이미지 25장, 폴더 6개", "캡션 .txt: 24장 있음, 1장 없음", "열 수 없음: 1장", "투명도 있음: 1장", "standing* 12장", "interaction* 6장"):
            self.assertIn(text, self.out)
        self.assertFalse(self.runs.exists())  # Reading only.
        pattern = r"/([^/]+/[^/]+)/[^/]+$"
        self.assertEqual(self.run_survey("--group", pattern, "--write"), 0)
        spec = tomllib.loads((self.runs / "custom.toml").read_text())
        folders = [s["image_dir"] for s in spec["datasets"][0]["subsets"]]
        self.assertEqual(folders, [str(self.root / w / s) for w, s in sorted(SKINS)])
        self.assertEqual(spec["general"]["caption_extension"], ".txt")
        with Image.open(self.runs / "survey.jpg") as picture:
            self.assertEqual(picture.width, 1920)
        self.assertEqual(self.run_survey("--group", pattern, "--write"), 0)  # Unchanged.
        (self.runs / "custom.toml").write_text("mine")
        self.assertEqual(self.run_survey("--group", pattern, "--write"), 3)
        self.assertEqual((self.runs / "custom.toml").read_text(), "mine")
        self.assertEqual(self.run_survey("--group", "^standing"), 2)
        self.assertIn("어느 묶음에도 들지 않는 이미지 13장", self.out)

    def caption(self, name, text):
        self.root.mkdir(parents=True, exist_ok=True)
        size = (80, 80) if "inter" in name else (30, 45)
        Image.new("RGB", size).save(self.root / f"{name}.png")
        if text is not None:
            (self.root / f"{name}.txt").write_text(text, encoding="utf-8")

    def test_captions_give_the_skins(self):
        for joint in (", ", " "):
            with self.subTest(joint):
                self.root = self.root.parent / f"set{len(joint)}"
                for who, artist, outfits in (("alice", "nin8", (1, 2)), ("bob", "nin9", (1, 12)), ("carol", "kim77", (1,))):
                    for o in outfits:
                        for k, kind in enumerate(("stand1", "stand2", "stand3", "inter")):
                            self.caption(f"{who}{o}_{kind}", joint.join((artist, who, str(o), "standing, smile")))
                listing = self.runs / f"{len(joint)}.json"
                self.assertEqual(self.run_survey("--captions", "--save-groups", str(listing)), 0, self.out)
                self.assertIn("작가 3명, 캐릭터 3명, 의상(캐릭터+번호) 5벌, 의상당 4~4장", self.out)
                self.assertIn("여러 작가가 그린 캐릭터: 0명", self.out)
                self.assertIn("1: alice, bob, carol", self.out)
                self.assertEqual(self.out.split("## 캡션의")[1].count("⚠"), 1)
                self.assertEqual(set(json.loads(listing.read_text()).values()), {"nin8 alice 1", "nin8 alice 2", "nin9 bob 1", "nin9 bob 12", "kim77 carol 1"})
                self.assertEqual(self.run_survey("--group", str(listing), "--write"), 0)
                self.assertIn("고른 묶음: 5개. 장수별 묶음 수: 4장 5개", self.out)
                (self.runs / "custom.toml").unlink()

    def test_preview_covers_every_kind(self):
        for kind in ("inter", "stand"):
            for k in range(40):
                self.caption(f"alice_01_{kind}_{k:04d}", None)
                self.caption(f"bob_02_{kind}_{k:04d}", None)
        self.assertEqual(self.run_survey("--group", r"^(.+?_\d+)_"), 0)
        shown = self.out.split("1행")[1].split("2행")[0]
        for text in ("inter_0000", "stand_0039", "alice_01] 80장", "70장 더"):
            self.assertIn(text, shown)

    def test_folder_without_outfits(self):
        top = self.root
        for folder, names in (("A", ("nin8, alice, 01, smile",) * 4), ("C", ("fanart, carol, smile", "fanart, carol, run", "nin8, carol, sit", " "))):
            self.root = top / folder
            for k, text in enumerate(names):
                self.caption(f"x_{k}", text)
        self.root = top
        self.assertEqual(self.run_survey("--captions"), 2)
        self.assertIn("맞지 않는 캡션 4장", self.out)
        listing = self.runs / "g.json"
        self.assertEqual(self.run_survey("--captions", "--whole", "C", "--save-groups", str(listing)), 2)
        for text in ("C: 의상 번호 없이 통째로 한 묶음, 4장", "'fanart' 2장, 'nin8' 1장", "'carol' 3장", "빈 이미지 1장: C/x_3.png",
                     "작가 이름 'nin8'이 들어 있음: 1장 예) C/x_2.png"):
            self.assertIn(text, self.out)
        self.assertNotIn("맞지 않는 캡션", self.out)
        self.assertEqual(sorted(json.loads(listing.read_text()).values()), ["nin8 alice 1"] * 4 + ["whole C"] * 4)
        (top / "C/x_3.txt").write_text("fanart, carol, sit")
        self.assertEqual(self.run_survey("--captions", "--whole", "C"), 0)
        self.assertEqual(self.run_survey("--group", str(listing)), 0)
        self.assertIn("고른 묶음: 2개", self.out)
        for wrong in (("--whole", "C"), ("--names", "--group", "x"), ("--captions", "--whole", "Z"), ("--captions", "--whole", "C", "--whole", "."),
                      ("--captions", "--whole", ".")):
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                self.run_survey(*wrong)

    def test_outfit_numbers_of_their_own(self):
        for who, outfit in (("alice", "01"), ("alice", "02"), ("bob", "04")):
            self.caption(f"{who}_{outfit}_stand_0001", f"nin8, {who}, {outfit}, smile")
        self.assertEqual(self.run_survey("--captions"), 0)
        self.assertIn("의상 번호는 캐릭터끼리 겹치지 않음", self.out)

    def test_similar_frames(self):
        self.root.mkdir()
        base = np.random.default_rng(0).integers(0, 256, (96, 96, 3), dtype=np.uint8).repeat(4, 0).repeat(4, 1)
        for k in range(12):
            moved = base.copy()
            if k % 6 >= 3:  # Loops between two poses. Only a small part moves.
                moved[40:120, 40:120] = 255 - moved[40:120, 40:120]
            moved[0, k] ^= 1  # No two files are the same.
            Image.fromarray(moved).save(self.root / f"alice_01_cutscene_{k:04d}.png")
            Image.fromarray(np.roll(base, 40 * k, 0)).save(self.root / f"alice_01_interaction_{k:04d}.png")
        Image.fromarray(base).save(self.root / "alice_01_standing.png")
        self.assertEqual(self.run_survey("--frames"), 0)
        for text in ("이어지는 그림 2묶음, 24장 (묶음당 12~12장", "나머지 1장은 낱장", "alice_01_cutscene: 12장 → 2, 2, 2",
                     "거의 똑같은 것만 뺌 (기준 1.2%): 전체 25장 중 "):
            self.assertIn(text, self.out)
        self.assertGreaterEqual(int(re.search(r"interaction: 12장 → (\d+)", self.out)[1]), 6)
        self.assertEqual(len(list(self.root.iterdir())), 25)
        self.assertTrue((self.runs / "frames.png").is_file())

    def test_closed_eyes_count_and_swaying_does_not(self):
        """Closed eyes change far fewer pixels than swaying does, so a plain average gets this wrong."""
        size, rng = 2048, np.random.default_rng(1)
        blobs = np.asarray(Image.fromarray(rng.integers(60, 200, (24, 24, 3), dtype=np.uint8)).resize((size // 2, size - 200)))
        still = np.zeros((size, size, 4), np.uint8)
        still[100:-100, 500:500 + size // 2] = np.dstack([blobs, np.full(blobs.shape[:2], 255, np.uint8)])
        still[600:680, 900:1100, :3] = 230
        still[610:670, 940:980, :3] = still[610:670, 1020:1060, :3] = 20  # Two eyes.
        closed = still.copy()
        closed[610:670, 940:1060, :3] = 230
        swayed = np.roll(still, 6, 1)
        flat = [x[..., :3].astype(int) * (x[..., 3:] > 0) for x in (still, closed, swayed)]
        self.assertLess(np.abs(flat[1] - flat[0]).mean(), np.abs(flat[2] - flat[0]).mean() / 3)
        self.root.mkdir()
        for k, picture in enumerate((still, swayed, closed)):
            Image.fromarray(picture).save(self.root / f"{k}.png", compress_level=1)
        pictures = np.stack([survey.thumb(dict(path=self.root / f"{k}.png")) for k in range(3)])
        with ThreadPoolExecutor(2) as pool:
            scores = survey.novelty(pictures, pool)
        self.assertEqual(scores[0], 1)
        self.assertLess(scores[1], survey.LEVELS[0])
        self.assertGreater(scores[2], survey.LEVELS[1])

    def test_caption_mistakes(self):
        for k in range(8):
            self.caption(f"alice_{k}", "nin8, alice, 3, smile")
        self.caption("alice_a", "nin8, Alice, 03, smile")
        self.caption("alice_b", "nin8, alicee, 3, smile")
        self.caption("alice_c", "kim7, alice, 3, smile")
        self.caption("alice_d", "nin8, alice, 4")
        self.caption("alice_e", "nin8, bob, 1, smile")
        self.caption("alice_f", "a girl, smile")
        self.caption("alice_g", None)
        listing = self.runs / "g.json"
        self.assertEqual(self.run_survey("--captions", "--save-groups", str(listing)), 2)
        for text in ("맞지 않는 캡션 2장", "alice_f.png: 'a girl, smile'", "alice_g.png: '(캡션 없음)'", "alice 10장 / Alice 1장", "3 10장 / 03 1장",
                     "alice 11장 / alicee 1장", "alice 3: kim7, nin8", "여러 작가가 그린 캐릭터: 1명", "번호만으로는 의상이 구분되지 않음): 1건. 3: alice, alicee", "설명이 없음: 1건. alice_d.png",
                     "alice_e.png → bob"):
            self.assertIn(text, self.out)
        table = json.loads(listing.read_text())
        self.assertIsNone(table[str(self.root / "alice_f.png")])
        self.assertEqual(table[str(self.root / "alice_a.png")], "nin8 alice 3")
        self.assertEqual(table[str(self.root / "alice_c.png")], "kim7 alice 3")
        before = {p.name: p.read_text() for p in self.root.glob("*.txt")}
        self.assertEqual(self.run_survey("--captions", r"^(?P<artist>\w+), (?P<character>\w+), (?P<outfit>\w+)"), 2)
        self.assertEqual(before, {p.name: p.read_text() for p in self.root.glob("*.txt")})
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            self.run_survey("--captions", "(.)")

    def test_irregular_names(self):
        """Mostly regular names. The exceptions are assigned by hand in a listing."""
        self.build(lambda w, s, k, n: f"{w}_{s}_{k}_{n}.png")
        odd = self.root / "AliceSummer-extra.png"
        Image.new("RGB", (90, 90)).save(odd)
        rule, listing = "^([^_]+_[^_]+)_", self.runs / "groups.json"
        self.runs.mkdir()
        self.assertEqual(self.run_survey("--group", rule, "--save-groups", str(listing)), 2)
        self.assertIn("AliceSummer-extra.png", self.out)
        table = json.loads(listing.read_text())
        self.assertEqual((len(table), table[str(odd)]), (25, None))
        with self.assertRaises(ValueError):
            grouping(str(listing))
        table[str(odd)] = table[str(self.root / "alice_summer_cutscene_0.png")]
        listing.write_text(json.dumps(table))
        self.assertEqual(self.run_survey("--group", str(listing)), 0)
        self.assertIn("4장 5개, 5장 1개", self.out)
        images = survey.walk(self.root)
        plan = Plan("2560:3,3072:1", 1, 42, "size", str(listing))
        plan.arrange({str(p): (1, Image.open(p).size) for p in images if p.suffix == ".png"})
        self.assertIn(str(odd), plan.used(1))  # The largest of its skin.
        old = plan.text
        listing.write_text(json.dumps(table | {str(odd): "alone"}))
        self.assertNotEqual(old, Plan("2560:3,3072:1", 1, 42, "size", str(listing)).text)
        self.assertEqual(self.run_survey("--group", str(listing)), 0)
        self.assertIn("1장뿐인 묶음 1개", self.out)

    def test_group_of(self):
        self.assertEqual(grouping(None)("/a/b/c.png"), "/a/b")
        self.assertEqual(grouping("^(.)")("/a/b/c.png"), ("/a/b", ("c",)))
        self.assertEqual(grouping("/([^/]+)/[^/]+$")("/a/b/c.png"), ("b",))
        self.assertIsNone(grouping("x")("/x/b/c.png"))
        for bad in ("(", str(self.root / "none.json")):
            with self.assertRaises((OSError, ValueError)):
                grouping(bad)


if __name__ == "__main__":
    unittest.main()
