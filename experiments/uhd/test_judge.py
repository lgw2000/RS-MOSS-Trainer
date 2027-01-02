import json
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import judge
from rs_moss.judges import nearest, skin_detail, unit

NAMES = ["hat", "beach", "shoes", "smile"]
CLOTHES = np.array([True, False, True, False])


def one(who, tags=(0, 0, 0, 0), style=(1, 0), **more):
    return dict(who=unit(np.float32(who)), tags=np.float32(tags), style=unit(np.float32(style)), **more)


class JudgeTests(unittest.TestCase):
    def setUp(self):
        holder = TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.root = Path(holder.name)

    def test_choose(self):
        """Half of the skins show an interaction, nothing that is drawn is compared with itself, and the other outfits
        of the drawn characters are among the candidates."""
        groups = {f"c{c}_{s:02d}": [f"/a/c{c}_{s:02d}_{kind}_{k}.png" for kind in ("char", "cutscene", *["dating"] * (c < 3 and s == 1)) for k in range(5)]
                  for c in range(12) for s in (1, 2)}
        groups |= {"whole B": [f"/b/{k}.png" for k in range(50)], "whole C": [f"/c/{k}.png" for k in range(29)]}
        drawn, pool = judge.choose(groups, 6, 2, 14, ["whole C"], re.compile("dating"), random.Random(1))
        skins = {g for g, _ in drawn if not g.startswith("whole")}
        self.assertEqual(len(skins), 6)
        self.assertEqual(sum(any("dating" in f for h, f in drawn if h == g) for g in skins), 3)
        self.assertEqual(sum(g == "whole C" for g, _ in drawn), 4)
        self.assertFalse({f for _, f in drawn} & {f for files in pool.values() for f in files})
        self.assertEqual(len(pool), 14)
        self.assertNotIn("whole B", pool)
        for g in skins:
            self.assertTrue({g[:-1] + "1", g[:-1] + "2"} <= pool.keys())
        self.assertEqual((drawn, pool), judge.choose(groups, 6, 2, 14, ["whole C"], re.compile("dating"), random.Random(1)))
        scenes = {(g, judge.scene(f)) for g, f in drawn if g != "whole C"}
        self.assertFalse({(g, judge.scene(f)) for g, files in pool.items() for f in files} & scenes)
        _, pool = judge.choose(groups, 6, 2, 14, ["whole C"], re.compile("dating"), random.Random(1), ["c9_02", "c11_01"])
        self.assertTrue({"c9_02", "c11_01", "c9_01", "c11_02"} <= pool.keys())  # Asked for by a prompt, with the other outfit.
        drawn, _ = judge.choose(groups, 4, 2, 14, [], re.compile("none"), random.Random(1))  # No interaction anywhere.
        self.assertEqual(len({g for g, _ in drawn}), 4)

    def trained(self, name, text=None):
        picture = self.root / f"{name}.png"
        if text is not None:
            np.savez(self.root / f"{name}_moss_te.npz", caption_0=np.array(text))
        return str(picture)

    def test_mixed(self):
        """Code, looks and clothes of a skin in a situation that its captions do not show."""
        looks = "1girl, red hair, {}red dress, serafuku"
        captions = {"standing": ("artist, 068001, ann, " + looks.format("") + ", standing, white background",),
                    "dating_a": ("artist, 068001, ann, 1girl, nude, bed",) * 3,
                    "cutscene_a_loop_1": ("artist, 068001_c, ann, " + looks.format("blue eyes, ") + ", fireplace, sitting",) * 2,
                    "cutscene_a_loop_2": ("artist, 068001, ann, " + looks.format("blue eyes, ") + ", fireplace, waving, beach, ocean",) * 2}
        groups = {"ann_068001": [self.trained(f"ann_068001_{s}_{k}", t) for s, texts in captions.items() for k, t in enumerate(texts)]}
        groups |= {"bob_1": [self.trained("bob_1_a_0", "")], "whole B": [self.trained("b", "ann, hat")]}
        make = lambda: judge.mixed_jobs(groups, ["whole B", "ann_068001"], 5, re.compile("dating"), random.Random(0))
        jobs = make()
        self.assertEqual((jobs, len(jobs)), (make(), 1))  # Nothing is known about bob.
        self.assertEqual(judge.said(jobs[0]), "artist, 068001, ann, 1girl, red hair, red dress, serafuku, " + judge.SITUATIONS[jobs[0]["situation"]])
        self.assertNotIn("dress", json.dumps(jobs))
        many = {f"p{k}_1": [self.trained(f"p{k}_1_a_0", f"artist, p{k}, waving, beach, blue sky, ocean, standing")] for k in range(16)}
        used = [j["situation"] for j in judge.mixed_jobs(many, [], 16, re.compile("dating"), random.Random(0))]
        self.assertEqual(set(used), set(range(8)) - {1})  # All of them, except the one that everybody was trained in.

    def test_codes(self):
        groups = {g: [self.trained(f"{g}_char_0", text)] for g, text in (
            ("ann_003393", "artist, 003393, ann, 1girl, red dress"), ("ann_003394", "artist, 003394_c, ann, 1girl, hat"),
            ("bob_068001", "artist, 068001, bob, 1boy, coat"), ("cat_000001", "artist, cat, 1girl"))}
        groups["whole B"] = [self.trained("b", "ann, hat")]
        jobs = judge.code_jobs(groups, 6, random.Random(0))
        self.assertEqual(len(jobs), 9)  # No code, no test.
        self.assertTrue(all(judge.character(j["group"]) != judge.character(j["other"]) for j in jobs))
        self.assertEqual(len({(j["group"], j["pair"]) for j in jobs}), 3)
        said = {(j["group"], j["code"]): judge.said(j) for j in jobs}
        self.assertEqual([said["ann_003394", k] for k in ("own", "none", "other")],
                         ["artist, 003394_c, ann, 1girl", "artist, ann, 1girl", "artist, 068001, ann, 1girl"])
        self.assertEqual(judge.short("artist, ann, 003393, 1girl, hat", "other", "artist, 068001, bob"), "artist, ann, 068001, 1girl")
        self.assertEqual(judge.short("artist, ann, 1girl, hat, 003393", "own", "artist, 068001, bob"), "artist, ann, 1girl, 003393")
        self.assertEqual(judge.code_jobs({g: groups[g] for g in ("ann_003393", "ann_003394")}, 6, random.Random(0)), [])
        self.assertNotIn("dress", json.dumps(jobs))
        groups["ann_003393_c"] = groups["ann_003393"]  # Another version of her outfit is not another character.
        self.assertEqual(judge.code_jobs({g: groups[g] for g in ("ann_003393", "ann_003393_c")}, 6, random.Random(0)), [])
        self.assertTrue(all(judge.code_jobs(groups, 2, random.Random(k))[0]["group"].startswith("ann") for k in range(9)))  # Two outfits first.

    def test_code_table(self):
        pool = {"ann_1": [one((1, 0), (1, 0, 0, 0))], "bob_1": [one((0, 1), (0, 0, 1, 0))]}
        jobs = [dict(group="ann_1", other="bob_1", code=k) for k in ("own", "none", "other")]
        rows = judge.code_table({"e1": [one((1, 0), t) for t in ((1, 0, 0, 0), (1, 0, .2, 0), (0, 0, 1, 0))]}, jobs, pool, CLOTHES)
        self.assertEqual([(r["mine"], r["theirs"]) for r in rows], [(1, 0), (1, 0), (0, 1)])
        text = judge.report([], pool, codes=rows)
        self.assertIn("| e1 | 다른 캐릭터의 코드 | 0% (0.00) | 100% (1.00) | 1장 |", text)

    def test_prompts(self):
        path = self.root / "p.txt"
        path.write_text("# new places\nmary_01\tmary at the sea\tbeach, straw hat\n\nmary_01\tmary\n")
        got = judge.read_prompts(path, {"mary_01": []})
        self.assertEqual([j["tags"] for j in got], [["beach", "straw_hat"], []])
        path.write_text("mary_01 + anna_02\tmary in the dress of anna\n")
        self.assertEqual([(j["group"], j["worn"]) for j in judge.read_prompts(path, {"mary_01": [], "anna_02": []})], [("mary_01", "anna_02")])
        path.write_text("john_01\tjohn\n")
        with self.assertRaises(ValueError):
            judge.read_prompts(path, {"mary_01": []})

    def test_table(self):
        pool = {"mary_01": [one((1, 0, 0), (1, 0, 0, 0))], "mary_02": [one((1, .1, 0), (0, 0, 1, 0))],
                "anna_01": [one((0, 1, 0), (1, 0, 0, 0), (1, 1))], "whole C": [one((0, 0, 1))]}
        self.assertEqual(nearest(one((1, .1, 0), (1, 0, 0, 0)), pool), "mary_02")
        self.assertEqual(nearest(one((1, .1, 0), (1, 0, 0, 0)), pool, CLOTHES), "mary_01")  # The clothes decide.
        jobs = [dict(group="mary_01", real="x"), dict(group="whole C", real="y"), dict(group="mary_02", prompt="p", tags=["beach", "smile", "no_such_tag"])]
        body = dict(bare=.2, detail=[1., 2., 2.])
        real = [one((1, 0, 0), (1, 0, 0, 0), veins=.2, **body), one((0, 0, 1), veins=.0, **body), None]
        drew = [one((1, 0, 0), (1, 0, 0, 0), veins=.1, bare=.3, detail=[.5, 2., 4.]), one((1, 0, 0), veins=.0, **body),
                one((0, 1, 0), (0, .9, 0, .1), (1, 1), veins=.0, **body)]
        first, second = judge.table({"real": real[:2], "lora": drew}, real, jobs, pool, CLOTHES, NAMES)
        self.assertEqual(first["count"]["veins"], 1)
        self.assertEqual([first[k] for k in ("character", "outfit", "extra", "veins")], [1, 1, 1, 1])
        self.assertAlmostEqual(first["fine"], 1)
        self.assertEqual([second[k] for k in ("character", "outfit", "extra", "seen")], [.5, .5, 0, .5])
        self.assertAlmostEqual(second["veins"], .5)
        self.assertAlmostEqual(second["fine"], .5, places=5)
        self.assertAlmostEqual(second["soft"], 2, places=5)
        self.assertAlmostEqual(second["style"], (2 ** -.5 + 1) / 2, places=5)  # Against the artist's other characters only.
        text = judge.report([first, second], pool)
        self.assertIn("| lora | 50% (2장) | 50% (2장) | 0% (1장) |", text)
        self.assertIn("캐릭터 33%, 의상 25%", text)

    def test_borrowed(self):
        """Mary in the clothes of Anna: her face is asked for, and the outfit is judged by the clothes alone."""
        pool = {"mary_01": [one((1, 0), (1, 0, 0, 0))], "anna_01": [one((0, 1), (0, 0, 1, 0))]}
        jobs = [dict(group="mary_01", prompt="p", worn="anna_01")] * 2
        row = judge.table({"lora": [one((1, .2), (0, 0, .9, 0)), one((1, .2), (.9, 0, 0, 0))]}, [None] * 2, jobs, pool, CLOTHES, NAMES)[0]
        self.assertEqual((row["character"], row["borrowed"]), (1, .5))
        self.assertNotIn("outfit", row)
        # The whole picture looks like Anna, whose clothes she wears. The head tells, and a picture without one does not count.
        pool = {"mary_01": [one((1, 0), (1, 0, 0, 0), head=unit(np.float32((1, 0)))), one((1, 0), head=None)], "anna_01": [one((0, 1), (0, 0, 1, 0), head=unit(np.float32((0, 1))))]}
        drew = [one((.1, 1), (0, 0, 1, 0), head=unit(np.float32((1, .2)))), one((.1, 1), (0, 0, 1, 0), head=None)]
        row = judge.table({"lora": drew}, [None] * 2, jobs, pool, CLOTHES, NAMES)[0]
        self.assertEqual((row["character"], row["count"]["character"], row["borrowed"]), (1, 1, 1))
        del pool["mary_01"][0]  # No real head to compare with: the whole picture is used.
        self.assertEqual(judge.table({"lora": drew}, [None] * 2, jobs, pool, CLOTHES, NAMES)[0]["character"], 0)

    def test_stray_veins(self):
        """Veins where the real picture has none do not hide in the share."""
        pool = {"mary_01": [one((1, 0))], "anna_01": [one((0, 1))]}
        jobs = [dict(group="mary_01", real="x")] * 2
        body = dict(bare=.5, detail=None)
        rows = judge.table({"lora": [one((1, 0), veins=.05, **body), one((1, 0), veins=.6, **body)]},
                           [one((1, 0), veins=.05, **body), one((1, 0), veins=0., **body)], jobs, pool, CLOTHES, NAMES)
        self.assertAlmostEqual(rows[0]["veins"], 1)
        self.assertAlmostEqual(rows[0]["stray"], .6)
        self.assertIn("60.0% (1장)", judge.report(rows, pool))

    def test_skin_detail(self):
        rng, on = np.random.default_rng(0), np.ones((200, 200), bool)
        grain = lambda s: np.repeat((180 + rng.normal(0, s, (200, 200)))[..., None], 3, 2)
        weak, strong = skin_detail(grain(1), on), skin_detail(grain(2), on)
        for a, b in zip(weak, strong):
            self.assertAlmostEqual(b / a, 2, delta=.2)
        self.assertIsNone(skin_detail(grain(1), ~on))

    def test_draw(self):
        """The real loop with a tiny MOSS: a LoRA changes the picture, is taken off again, and finished pictures stay."""
        import sys
        import torch
        from safetensors.torch import save_file
        sys.path.insert(0, str(judge.RUNTIME / "stock"))
        from library import flux2_vae, moss_image_models, moss_image_utils
        torch.manual_seed(0)
        net = moss_image_models.MossImage(dim=48, ffn_dim=64, num_heads=2, num_layers=23, text_dim=32, freq_dim=32, latent_channels=128).to(torch.bfloat16)
        for p in net.parameters():
            torch.nn.init.normal_(p, std=.2)
        name, layer = next((n, m) for n, m in net.named_modules() if n.startswith("layers.3.") and isinstance(m, torch.nn.Linear))
        key = "lora_unet_" + name.replace(".", "_")
        save_file({key + ".lora_down.weight": torch.ones(2, layer.in_features), key + ".lora_up.weight": torch.ones(layer.out_features, 2)},
                  self.root / "l.safetensors")
        vae = type("V", (), dict(eval=lambda s: s, decode_from_dit=lambda s, z: torch.tanh(z[:, :3].repeat_interleave(16, 2).repeat_interleave(16, 3))))()
        cache = self.root / "x_moss_te.npz"
        np.savez(cache, prompt_embeds=torch.randn(5, 32).to(torch.bfloat16).view(torch.uint16).numpy(), attn_mask=np.ones(5, np.int32))
        jobs = [dict(group="a", real=str(self.root / "x.png"), size=[96, 64]), dict(group="a", prompt="sea", size=[64, 64])]
        jobs += [dict(group="a", real="x", lender="y", code=k, noise=7, size=[64, 64]) for k in ("own", "other")]
        for label in ("out",):
            (self.root / label).mkdir()
        fakes = (patch.object(judge, "cached_text", lambda f: "artist, 003393, ann, 1girl, hat" if f == "x" else "artist, 068001_c, bob"),
                 patch.object(judge, "DEVICE", "cpu"), patch.object(moss_image_utils, "load_text_encoder", lambda *a: None),
                 patch.object(moss_image_utils, "load_tokenizer", lambda *a: None), patch.object(moss_image_utils, "tokenize_prompts", lambda t, texts: texts),
                 patch.object(moss_image_utils, "encode_tokens", lambda e, texts, d: [torch.full((3, 32), float(len(x))) for x in texts]),
                 patch.object(moss_image_utils, "load_moss_image_model", lambda *a: net), patch.object(flux2_vae, "load_flux2_vae", lambda *a: vae), patch("builtins.print"))
        for f in fakes:
            f.start()
            self.addCleanup(f.stop)
        run = lambda models: judge.draw(jobs, models, 512, 2, 4.0, 1, self.root / "out", self.root)
        run({"base": None, "lora": self.root / "l.safetensors", "again": None})
        read = lambda label, k: np.asarray(Image.open(self.root / "out" / label / f"{k:03d}.png"))
        self.assertEqual(read("base", 0).shape, (64, 96, 3))
        for k in range(2):
            self.assertTrue((read("base", k) == read("again", k)).all())
            self.assertTrue((read("base", k) != read("lora", k)).any())
        self.assertFalse((self.root / "out" / "base" / "002.png").exists())  # The base model knows no code.
        self.assertTrue((read("lora", 2) != read("lora", 3)).any())
        Image.new("RGB", (8, 8)).save(self.root / "out" / "base" / "001.png")
        run({"base": None})
        self.assertEqual(read("base", 1).shape, (8, 8, 3))

    def test_main(self):
        """A whole run without the networks. The second one only draws what is new and refuses a different plan."""
        import torch
        from safetensors.torch import save_file
        table = {}
        for g in ("mary_01", "mary_02", "anna_01", "whole C"):
            for k in range(4):
                f = self.root / f"{g}_dating_{k}.png"
                Image.new("RGB", (640, 480), (60 * k, 90, 90)).save(f)
                f.with_name(f.stem + "_moss_te.npz").touch()
                table[str(f)] = g
        (self.root / "g.json").write_text(json.dumps(table | {"/gone.png": None}))
        (self.root / "p.txt").write_text("mary_01\tmary at the sea\tbeach\n")
        for n in "ab":
            save_file({n: torch.ones(1)}, self.root / f"{n}.safetensors", {})
        calls = []

        def draw(jobs, models, size, steps, guidance, seed, out, folder):
            for label in models:
                (out / label).mkdir(exist_ok=True)
                for k, j in enumerate(jobs):
                    if judge.drawn_by(models[label], j) and not (out / label / f"{k:03d}.png").exists():
                        calls.append((label, k))
                        Image.new("RGB", tuple(j["size"]), (0, 100, 0)).save(out / label / f"{k:03d}.png")

        class Ruler:
            judges = type("J", (), dict(clothes=CLOTHES, names=NAMES))

            def __call__(self, picture, body=True):
                return one((1, 0, 0), **dict(veins=.1, bare=.5, detail=[1., 1., 1.]) if body else {})

        run = lambda *more: judge.main(["--group", str(self.root / "g.json"), "--out", str(self.root / "out"), "--models", str(self.root), "--size", "512",
                                        "--skins", "2", "--extra", "C", "--prompts", str(self.root / "p.txt"), *more])
        with patch("builtins.print"), patch("sys.stderr"), patch.object(judge, "draw", draw), patch.object(judge, "Ruler", Ruler):
            self.assertEqual(run("--lora", f"e1={self.root}/a.safetensors"), 0)
            count = len(calls)
            self.assertEqual(count, 2 * (2 * 2 + 3 + 1))
            self.assertEqual(run("--lora", f"e1={self.root}/a.safetensors", f"e2={self.root}/b.safetensors"), 0)
            self.assertEqual({c[0] for c in calls[count:]}, {"e2"})
            text = (self.root / "out" / "table.md").read_text()
            self.assertEqual([line.split("|")[1].strip() for line in text.splitlines() if line.startswith("| ") and "캐릭터" not in line],
                             ["원본", "순정", "e1", "e2", "순정", "e1", "e2"])
            self.assertTrue((self.root / "out" / "sheet.jpg").is_file())
            for wrong in (("--steps", "9"), ("--lora", f"e1={self.root}/b.safetensors"), ("--extra", "D"), ("--lora", "e3=/none")):
                with self.assertRaises(SystemExit):
                    run(*wrong)
            # New combinations and outfit codes, in a folder of their own. Captions reach no file.
            for g, code in (("mary_01", "003393, "), ("anna_01", "068001, "), ("mary_02", "")):
                for k in range(4):
                    picture = self.root / f"{g}_{'abcd'[k]}_{k}.png"  # Four scenes.
                    Image.new("RGB", (640, 480), (60 * k, 90, 90)).save(picture)
                    table[str(picture)] = g
                    np.savez(self.root / f"{picture.stem}_moss_te.npz", caption_0=np.array(f"artist, {code}{g[:4]}, 1girl, secret, " + ", ".join(f"{n}{k}" for n in "pqrs")))
                    del table[str(self.root / f"{g}_dating_{k}.png")]
            (self.root / "g.json").write_text(json.dumps(table))
            count, more = len(calls), ("--mixed", "1", "--codes", "2", "--lora", f"e1={self.root}/a.safetensors")
            self.assertEqual(run(*more, "--out", str(self.root / "new")), 0)
            self.assertEqual(len(calls) - count, 2 * (2 * 2 + 3 + 1 + 1) + 2 * 3)
            text = (self.root / "new" / "table.md").read_text()
            for part in ("## 처음 보는 조합", "## 스킨코드 확인", "| e1 | 코드 없음 |"):
                self.assertIn(part, text)
            self.assertNotIn("| 순정 | 맞는 코드", text)
            self.assertEqual(run(*more, "--out", str(self.root / "new")), 0)
            np.savez(self.root / "mary_01_a_0_moss_te.npz", caption_0=np.array("artist, 003393, mary, changed"))
            for name in ("mary_01_b_1", "mary_01_c_2", "mary_01_d_3", "anna_01_a_0", "anna_01_b_1", "anna_01_c_2", "anna_01_d_3"):
                np.savez(self.root / f"{name}_moss_te.npz", caption_0=np.array("artist, 003393, mary, changed"))
            with self.assertRaises(SystemExit):  # Old pictures of other prompts.
                run(*more, "--out", str(self.root / "new"))
            self.assertFalse(any("secret" in p.read_text() for p in (self.root / "new").iterdir() if p.suffix in (".json", ".md")))


if __name__ == "__main__":
    unittest.main()
