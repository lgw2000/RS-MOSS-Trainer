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

    def test_strongest(self):
        within, core, depth = np.ones((400, 400), bool), np.zeros((400, 400), bool), np.zeros((400, 400), np.float32)
        self.assertFalse(maker.strongest(core, depth, within).any())
        core[50], core[300, 100:140] = True, True
        depth[50], depth[300, 100:140] = 1, 5
        self.assertEqual(maker.strongest(core, depth, within)[[50, 300], [200, 120]].tolist(), [True, True])
        core[::20], core[:, 200] = True, True  # One net that is larger than MOST: its deepest part, not nothing.
        depth[core] = 1
        depth[100, 100:200] = 9
        got = maker.strongest(core, depth, within)
        self.assertTrue(got[100, 100:200].all())
        self.assertTrue(.9 * maker.MOST < got.mean() <= maker.MOST)
        self.assertFalse(maker.strongest(core, depth, ~within).any())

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

    def test_veins(self):
        """What counts as a vein. Every rule of veins() is needed for one of these."""
        rng = np.random.default_rng(0)

        def found(line, skin=(225, 185, 170), count=4, wide=3, white=0., noise=.3, colour=0., shade=12, tall=None, bend=60., axis=(1, 1.2, 1.2), ramp=0):
            """(share of the line that is found, found lines per 1,000 pixels) at half size."""
            y, x = np.mgrid[:600, :500].astype(np.float32)
            picture = np.array(skin, np.float32) + shade * (np.sin(x / bend) * np.cos(y / bend))[..., None] * np.array(axis, np.float32)
            on = np.zeros((600, 500), bool)
            for k in range(count):
                at = int(500 * (k + .5) / count)
                on[60:60 + (tall or 480), at:at + wide] = True
                if ramp:
                    picture += np.maximum(0, 1 - np.abs(x - at) / ramp)[..., None] * np.array(line, np.float32)
            picture[on] += (255 - picture[on]) * white if white else np.array(line, np.float32)
            picture += rng.normal(0, noise, on.shape)[..., None] + rng.normal(0, colour, picture.shape)
            core, _ = maker.veins(np.clip(picture, 0, 255).round().astype(np.uint8), np.ones(on.shape, bool))
            return float(core[on].mean()) if count else 0., 1000 * float(core.mean())

        blue = (-6, -4, 3)
        for name, case in {
                "blue": dict(line=blue), "pink": dict(line=(0, -7, 3)), "glowing": dict(line=(8, -1, 10), skin=(180, 128, 137)),
                "many on smooth skin": dict(line=(-12, -8, 6), count=8, bend=170.), "thin": dict(line=blue, wide=1), "faint": dict(line=(-2, -1.3, 1)),
                "wide": dict(line=blue, wide=16), "pale": dict(line=blue, skin=(255, 235, 225), shade=2),
                "dark skin": dict(line=blue, skin=(120, 80, 70))}.items():
            with self.subTest(name):
                self.assertGreater(found(**case)[0], .55)
        for name, case in {
                "nothing": dict(line=blue, count=0), "darker": dict(line=(-8, -9.6, -9.6)), "reflection": dict(line=blue, white=.15),
                "reflection, red full": dict(line=blue, skin=(255, 225, 140), white=.15, shade=2), "sweat": dict(line=(6, 6, 0)),
                "fold in warm shading": dict(line=(-9, -9, -5), axis=(1, 1, .55)), "bend": dict(line=(-24, -16, 12), wide=0, count=2, ramp=70),
                "outline": dict(line=(-90, -70, -20)), "speck": dict(line=blue, tall=20), "below the noise": dict(line=(-1.5, -1, .8), colour=3.)}.items():
            with self.subTest(name):
                self.assertLess(found(**case)[1], .5)

    def test_maker(self):
        pictures = self.root / "a"
        pictures.mkdir()
        rng = np.random.default_rng(0)
        for name, line in (("veins", (-6, -4, 3)), ("pink", (0, -7, 3)), ("folds", (-6, -7, -7)), ("sweat", (6, 6, 0)), ("plain", (0, 0, 0))):
            x = np.full((1000, 800, 4), (40, 60, 160, 255), np.float32)
            y = np.arange(700, dtype=np.float32)[:, None]
            x[150:850, 100:700, :3] = np.array((206, 160, 144)) + 12 * np.sin(y / 90)[..., None] * (1, 1.2, 1.2)  # Shading.
            x[400:440, 380:420, :3] = 255  # A highlight inside the skin.
            for k in range(3):
                x[250:750, 200 + 170 * k:206 + 170 * k, :3] += line
            x[..., :3] += rng.normal(0, .6, x.shape[:2])[..., None]
            x[:100, :, 3] = 0  # Becomes white, which the finder below takes for skin.
            Image.fromarray(np.clip(x, 0, 255).round().astype(np.uint8)).save(pictures / f"{name}.png")
        (pictures / "broken.png").write_text("x")
        Image.new("RGB", (3, 5)).save(pictures / "tiny.png")
        clear = Image.open(pictures / "veins.png")
        clear.putalpha(0)
        clear.save(pictures / "clear.png")
        before = sorted(pictures.iterdir())
        red = lambda picture: (picture[::8, ::8, 0] > 130).astype(np.float32) - .5  # In place of the network.
        with patch("builtins.print"), patch.object(maker, "weights"), patch.object(maker, "Skin", lambda path: red):
            maker.main([str(pictures), "--out", str(self.root / "out"), "--resolution", "1024", "--workers", "1"])
            self.assertEqual(sorted(pictures.iterdir()), before)
            masks = read(self.root / "out")
            self.assertEqual(sorted(Path(p).name for p in masks), ["pink.png", "veins.png"])
            for path in masks.values():
                got = np.asarray(Image.open(path))
                self.assertAlmostEqual((got > 100).mean(), 600 * 700 / (800 * 1000), delta=.02)
                self.assertEqual((got[3, 3], got[25, 60]), (0, 128))  # Outside, and on skin above the lines.
                self.assertEqual((np.diff((got[70] > 200).astype(int)) == 1).sum(), 3)
                self.assertTrue(.08 < (got > 200).sum() / (got > 100).sum() < .15)
            self.assertTrue((self.root / "out" / "sheet.jpg").is_file())
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                maker.main([str(pictures), "--out", str(self.root / "out")])
        (self.root / "b").mkdir()
        (self.root / "b" / "broken.png").write_text("x")
        with patch("builtins.print"), patch.object(maker, "weights"), patch.object(maker, "Skin"):
            self.assertEqual(maker.main([str(self.root / "b"), "--out", str(self.root / "none"), "--workers", "1"]), 1)


if __name__ == "__main__":
    unittest.main()
