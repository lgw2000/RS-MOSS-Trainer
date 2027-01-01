"""CPU tests for --focus and focus.py. check_midrun.py runs the masks through real sd-scripts datasets."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from safetensors.torch import save_file
import torch

import focus as maker
from rs_moss import veins
from rs_moss.focus import Focus, read, shares
from rs_moss.skin import Skin, features, guided, weights


STORED = [-.099181, .170854, -.965301]


class FocusTests(unittest.TestCase):
    def setUp(self):
        self.stack = tempfile.TemporaryDirectory()
        self.root = Path(self.stack.name)
        self.addCleanup(self.stack.cleanup)

    def folder(self, table=None):
        out = self.root / "masks"
        out.mkdir()
        Image.new("L", (40, 30), 255).save(out / "1.png")
        (out / "focus.json").write_text(json.dumps(table or {"/d/a.png": "1.png"}))
        return out

    def test_shares(self):
        mask = np.zeros((40, 80), np.uint8)
        mask[:, 40:] = 128
        mask[20:, 40:] = 255
        got = shares(Image.fromarray(mask), (660, 330), (640, 320))  # Ten pixels cut on the left, five on top.
        self.assertEqual(got.shape, (2, 20, 40))
        self.assertEqual((got[0, :, :19].max(), got[0, :, 21:].min()), (0, 1))
        self.assertEqual((got[1, :9].max(), got[1, 11:, 21:].min()), (0, 1))
        self.assertAlmostEqual(got[0].mean().item(), .5, delta=.01)
        self.assertAlmostEqual(got[1].mean().item(), .25, delta=.01)
        with self.assertRaises(ValueError):
            shares(Image.fromarray(mask), (330, 660), (320, 640))

    def test_weights(self):
        focus = Focus(self.folder(), 3, 5, .8)
        weighting, marked = torch.ones(1, 1, 1, 1), torch.tensor([[[0., 1.], [.5, 1.]], [[0., 0.], [0., 1.]]])
        self.assertIs(focus.apply(weighting, torch.tensor([500.]), {}), weighting)
        self.assertIs(focus.apply(weighting, torch.tensor([800.]), {"focus": marked}), weighting)
        for before in (weighting, None):
            got = focus.apply(before, torch.tensor([799.]), {"focus": marked})
            self.assertEqual(got.tolist(), [[[[1, 3], [2, 5]]]])
        self.assertEqual(Focus(self.root / "masks", 3, 5, 1).apply(None, torch.tensor([1000.]), {"focus": marked}).max(), 5)
        self.assertNotEqual(focus.text, Focus(self.root / "masks", 3, 4, .8).text)
        Image.new("L", (40, 30), 9).save(self.root / "masks" / "1.png")
        self.assertNotEqual(focus.text, Focus(self.root / "masks", 3, 5, .8).text)

    def test_small_masks_and_early_refusal(self):
        for size in ((330, 215), (255, 400), (480, 319), (208, 199)):
            shares(Image.new("L", (size[0] // 8, size[1] // 8)), size, tuple(v - v % 16 for v in size))
        info = SimpleNamespace(absolute_path="/d/a.png", resized_size=(640, 480), bucket_reso=(640, 480))
        focus, group = Focus(self.folder(), 3, 5, .8), SimpleNamespace(datasets=[SimpleNamespace(image_data={"a": info})])
        with patch("builtins.print"):
            focus.bind(group)
            info.resized_size = info.bucket_reso = (640, 640)
            with self.assertRaisesRegex(ValueError, "1 masks cannot"):
                focus.bind(group)
            info.absolute_path = "/e/a.png"
            with self.assertRaisesRegex(ValueError, "none of the training"):
                focus.bind(group)

    def test_refuses_incomplete_folders(self):
        with self.assertRaises(ValueError):
            read(self.folder({"/d/a.png": "2.png"}))
        (self.root / "masks" / "focus.json").write_text("{}")
        with self.assertRaises(ValueError):
            read(self.root / "masks")

    def test_skin_network(self):
        """Shapes and the readout, with made-up weights. The real ones gave the same values as timm."""
        g = torch.Generator().manual_seed(0)
        r = lambda *shape: .03 * torch.randn(shape, generator=g)
        net = {"cls_token": r(1, 1, 384), "reg_token": r(1, 4, 384), "patch_embed.proj.weight": r(384, 3, 16, 16),
               "patch_embed.proj.bias": r(384), "norm.weight": torch.ones(384), "norm.bias": torch.zeros(384)}
        for k in range(12):
            b = f"blocks.{k}."
            net |= {b + "attn.qkv.weight": r(1152, 384), b + "attn.proj.weight": r(384, 384), b + "attn.proj.bias": r(384),
                    b + "mlp.fc1.weight": r(1536, 384), b + "mlp.fc1.bias": r(1536), b + "mlp.fc2.weight": r(384, 1536), b + "mlp.fc2.bias": r(384)}
            net |= {b + f"norm{n}.{v}": torch.full((384,), float(v == "weight")) for n in (1, 2) for v in ("weight", "bias")}
            net |= {b + f"gamma_{n}": torch.ones(384) for n in (1, 2)}
        save_file(net, self.root / "net.safetensors")
        with self.assertRaisesRegex(ValueError, "is not"):
            weights(self.root / "net.safetensors")
        got = Skin(self.root / "net.safetensors", "cpu")(np.random.default_rng(0).integers(0, 255, (400, 240, 3), np.uint8))
        self.assertEqual(got.shape, (50, 30))
        self.assertTrue(np.isfinite(got).all())
        got = features(torch.linspace(-1, 1, 3 * 48 * 64).reshape(1, 3, 48, 64), net)
        np.testing.assert_allclose(got[[0, 1, 2], [0, 3, 2], [0, 100, 300]], STORED, rtol=1e-3)
        skin = Skin(self.root / "net.safetensors", "cpu")
        skin.weight, skin.bias = torch.full_like(skin.weight, .1), 0.
        picture = np.zeros((512, 512, 3), np.uint8)
        picture[:, 256:] = (225, 185, 170)

        def seen(x, w):
            np.testing.assert_allclose(x[0, :, 8, [8, -8]].T, (np.array(((0, 0, 0), (225, 185, 170))) / 255 - (.485, .456, .406)) / (.229, .224, .225), atol=1e-2)
            return x.mean(1)[0, 8::16, 8::16, None].expand(-1, -1, 384)

        with patch("rs_moss.skin.features", seen):
            got = skin(picture)
        self.assertTrue((got[:, :32] < 0).all() and (got[:, 32:] > 0).all())
        rough = np.where(np.arange(64) < 35, -1, 1) * np.ones((64, 1), np.float32)  # Three cells off: the edge in the picture wins.
        got = guided(picture[::8, ::8], rough.astype(np.float32))
        self.assertTrue(got[:, 32].min() > got[:, 31].max() + .5)

    def test_large_network(self):
        """The large DINOv3 has gates in its blocks. With a gate that is always open it is the plain sum."""
        g = torch.Generator().manual_seed(0)
        r = lambda *shape: .03 * torch.randn(shape, generator=g)
        net = {"cls_token": r(1, 1, 128), "reg_token": r(1, 4, 128), "patch_embed.proj.weight": r(128, 3, 16, 16),
               "patch_embed.proj.bias": r(128), "norm.weight": torch.ones(128), "norm.bias": torch.zeros(128)}
        b = "blocks.0."
        net |= {b + "attn.qkv.weight": r(384, 128), b + "attn.proj.weight": torch.zeros(128, 128), b + "attn.proj.bias": torch.zeros(128),
                b + "mlp.fc1_g.weight": torch.zeros(256, 128), b + "mlp.fc1_g.bias": torch.ones(256), b + "mlp.fc1_x.weight": torch.eye(128).repeat(2, 1),
                b + "mlp.fc1_x.bias": torch.zeros(256), b + "mlp.fc2.weight": torch.eye(128).repeat(1, 2), b + "mlp.fc2.bias": torch.zeros(128)}
        net |= {b + f"norm{n}.{v}": torch.full((128,), float(v == "weight")) for n in (1, 2) for v in ("weight", "bias")}
        net |= {b + "gamma_1": torch.ones(128), b + "gamma_2": torch.ones(128)}
        x = torch.linspace(-1, 1, 3 * 32 * 48).reshape(1, 3, 32, 48)
        norm = lambda v: torch.nn.functional.layer_norm(v, (128,), eps=1e-5)
        y = torch.nn.functional.conv2d(x, net["patch_embed.proj.weight"], net["patch_embed.proj.bias"], stride=16)[0].permute(1, 2, 0)
        want = norm(y + 2 * torch.nn.functional.silu(torch.ones(())) * norm(y))
        np.testing.assert_allclose(features(x, net), want, rtol=1e-4, atol=1e-5)
        self.assertEqual(features(x.to(torch.bfloat16), {k: v.to(torch.bfloat16) for k, v in net.items()}).dtype, torch.bfloat16)

    def finder(self, number):
        """Veins with the trained line networks, and a readout that only looks at one of its numbers."""
        save_file({"x": torch.zeros(1)}, self.root / "large.safetensors")
        found = veins.Veins(self.root / "large.safetensors", "cpu")
        self.assertEqual(found.readout["weight"].shape, (1280 + len(veins.LEVELS) * len(veins.AROUND) + 1,))
        found.readout = dict(mean=np.zeros(1, np.float32), scale=np.ones(1, np.float32), bias=np.float32(1.6),
                             weight=np.eye(1290, dtype=np.float32)[1280 + number])
        return found

    def test_lines(self):
        """Faint dark lines are found. Smooth skin, grain, the rim and whatever is not skin are not."""
        rng = np.random.default_rng(0)
        picture = np.full((1536, 1200, 3), (225, 185, 170), np.float32)
        marked = np.zeros(picture.shape[:2], bool)
        marked[200:1300, 100:1100] = True
        for k in range(14):  # A bent line every 50 pixels, in the upper left part of the skin only.
            x = np.arange(260, 700)
            y = (300 + 30 * k + 9 * np.sin(x / 17 + k) + 5 * np.sin(x / 7)).astype(int)
            for wide in range(2):
                picture[y + wide, x] -= (4, 3.4, 2.4)
        picture += rng.normal(0, .4, picture.shape[:2])[..., None]
        half = np.clip(picture, 0, 255).round().astype(np.uint8)
        whole = np.repeat(np.repeat(half, 2, 0), 2, 1)

        def seen(x, w):
            self.assertEqual(x.shape, (1, 3, 1024, 1024))
            self.assertGreater(float(x[0, 2, 5, -5]), 2.5)  # Filled up with white on the right.
            return torch.zeros(64, 64, 1280)

        with patch("rs_moss.veins.features", seen):
            got = self.finder(0)(whole, half, marked)
        self.assertEqual(got.shape, marked.shape)
        self.assertGreater(got[330:680, 300:660].mean(), .6)
        self.assertLess(got[900:].mean() + got[:, 850:].mean(), .01)
        self.assertFalse((got & ~marked).any())

    def test_open_skin(self):
        picture = np.full((300, 300, 3), 180, np.float32)
        picture[100:110, 50:250] = 60    # An outline.
        picture[200:204, 50:250] = 250   # A highlight.
        got = veins.open_skin(picture, np.ones((300, 300), bool))
        self.assertFalse(got[98:112, 60:240].any() or got[198:206, 60:240].any())
        self.assertTrue(got[20:60, 20:280].all() and got[240:280, 20:280].all())
        self.assertFalse(veins.open_skin(picture, np.zeros((300, 300), bool)).any())

    def test_maker(self):
        pictures = self.root / "a"
        pictures.mkdir()
        for name, blue in (("veins", 300), ("few", 40), ("plain", 0)):
            x = np.full((1000, 800, 4), (40, 60, 160, 255), np.uint8)
            x[150:850, 100:700, :3] = (206, 160, 144)
            x[250:250 + blue, 200:500, 2] = 200  # What the finder below takes for veins.
            x[:100, :, 3] = 0  # Becomes white, which the one for skin takes for skin.
            Image.fromarray(x).save(pictures / f"{name}.png")
        (pictures / "broken.png").write_text("x")
        Image.new("RGB", (3, 5)).save(pictures / "tiny.png")
        clear = Image.open(pictures / "veins.png")
        clear.putalpha(0)
        clear.save(pictures / "clear.png")
        before = sorted(pictures.iterdir())
        red = lambda picture: (picture[::8, ::8, 0] > 130).astype(np.float32) - .5  # In place of the networks.

        def blue(picture, half, marked):
            self.assertEqual((picture.shape[0] // 2, picture.shape[1] // 2), half.shape[:2])
            return marked & (half[..., 2] > 180)

        with patch("builtins.print"), patch.object(maker.skin, "weights"), patch.object(maker.veins, "weights"), \
                patch.object(maker.skin, "Skin", lambda path: red), patch.object(maker.veins, "Veins", lambda path: blue):
            maker.main([str(pictures), "--out", str(self.root / "out"), "--resolution", "1024", "--workers", "1", "--least-veins", ".05"])
            self.assertEqual(sorted(pictures.iterdir()), before)
            masks = read(self.root / "out")
            self.assertEqual([Path(p).name for p in masks], ["veins.png"])
            got = np.asarray(Image.open(next(iter(masks.values()))))
            self.assertAlmostEqual((got > 100).mean(), 600 * 700 / (800 * 1000), delta=.02)
            self.assertAlmostEqual((got > 200).mean(), 300 * 300 / (800 * 1000), delta=.01)
            self.assertEqual((got[3, 3], got[25, 60], got[50, 40]), (0, 128, 255))  # Outside, on skin, on veins.
            self.assertEqual(len((self.root / "out" / "scores.tsv").read_text().splitlines()), 5)
            self.assertTrue((self.root / "out" / "sheet.jpg").is_file())
            # The same folder again looks at nothing twice, and can choose with another threshold.
            again = [str(pictures), "--out", str(self.root / "out"), "--resolution", "1024", "--workers", "1", "--least-veins"]
            with patch.object(maker, "look", side_effect=lambda job: "broken"):
                maker.main([*again, ".005"])
                self.assertEqual([Path(p).name for p in read(self.root / "out")], ["veins.png", "few.png"])
                log = self.root / "out" / "rows.jsonl"
                lines = log.read_text().splitlines()
                log.write_text("\n".join(lines[:-1]) + "\n" + lines[-1][:20])  # Stopped while it wrote.
            maker.main([*again, ".05"])
            self.assertEqual([Path(p).name for p in read(self.root / "out")], ["veins.png"])
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                maker.main([str(pictures), "--out", str(self.root / "out")])
        (self.root / "b").mkdir()
        (self.root / "b" / "broken.png").write_text("x")
        with patch("builtins.print"), patch.object(maker.skin, "weights"), patch.object(maker.veins, "weights"), \
                patch.object(maker.skin, "Skin"), patch.object(maker.veins, "Veins"):
            self.assertEqual(maker.main([str(self.root / "b"), "--out", str(self.root / "none"), "--workers", "1"]), 1)


if __name__ == "__main__":
    unittest.main()
