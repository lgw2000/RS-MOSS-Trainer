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
        for label in ("out",):
            (self.root / label).mkdir()
        fakes = (patch.object(judge, "DEVICE", "cpu"), patch.object(moss_image_utils, "load_text_encoder", lambda *a: None),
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
        Image.new("RGB", (8, 8)).save(self.root / "out" / "base" / "001.png")
        run({"base": None})
        self.assertEqual(read("base", 1).shape, (8, 8, 3))

    def test_main(self):
        """A whole run without the networks. The second one only draws what is new and refuses a different plan."""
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
            (self.root / f"{n}.safetensors").write_text(n)
        calls = []

        def draw(jobs, models, size, steps, guidance, seed, out, folder):
            for label in models:
                (out / label).mkdir(exist_ok=True)
                for k, j in enumerate(jobs):
                    if not (out / label / f"{k:03d}.png").exists():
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


if __name__ == "__main__":
    unittest.main()
