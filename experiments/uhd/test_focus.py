"""CPU tests for --focus and focus.py. check_midrun.py runs the masks through real sd-scripts datasets."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import focus as maker
from rs_moss.focus import Focus, read, shares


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
        mask[:, 40:] = 255
        got = shares(Image.fromarray(mask), (660, 330), (640, 320))  # Ten pixels cut on the left, five on top.
        self.assertEqual(got.shape, (20, 40))
        self.assertEqual((got[:, :19].max(), got[:, 21:].min()), (0, 1))
        self.assertAlmostEqual(got.mean().item(), .5, delta=.01)
        with self.assertRaises(ValueError):
            shares(Image.fromarray(mask), (330, 660), (320, 640))

    def test_weights(self):
        focus = Focus(self.folder(), 3, .8)
        weighting, marked = torch.ones(1, 1, 1, 1), torch.tensor([[0., 1.], [.5, 0.]])
        self.assertIs(focus.apply(weighting, torch.tensor([500.]), {}), weighting)
        self.assertIs(focus.apply(weighting, torch.tensor([800.]), {"focus": marked}), weighting)
        for before in (weighting, None):
            got = focus.apply(before, torch.tensor([799.]), {"focus": marked})
            self.assertEqual(got.tolist(), [[[[1, 3], [2, 1]]]])
        self.assertEqual(Focus(self.root / "masks", 3, 1).apply(None, torch.tensor([1000.]), {"focus": marked}).max(), 3)
        self.assertNotEqual(focus.text, Focus(self.root / "masks", 2, .8).text)
        Image.new("L", (40, 30), 9).save(self.root / "masks" / "1.png")
        self.assertNotEqual(focus.text, Focus(self.root / "masks", 3, .8).text)

    def test_small_masks_and_early_refusal(self):
        for size in ((330, 215), (255, 400), (480, 319), (208, 199)):
            shares(Image.new("L", (size[0] // 8, size[1] // 8)), size, tuple(v - v % 16 for v in size))
        info = SimpleNamespace(absolute_path="/d/a.png", resized_size=(640, 480), bucket_reso=(640, 480))
        focus, group = Focus(self.folder(), 3, .8), SimpleNamespace(datasets=[SimpleNamespace(image_data={"a": info})])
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

    def test_maker(self):
        pictures = self.root / "a"
        pictures.mkdir()
        rng = np.random.default_rng(0)
        for name, lined in (("veins", True), ("plain", False)):
            x = np.full((700, 600, 4), (40, 60, 160, 255), np.uint8)
            x[100:600, 100:500, :3] = (236, 200, 184)
            x[300:330, 280:310, :3] = 255  # A highlight inside the skin.
            for k in range(8 if lined else 0):
                x[150:550, 130 + 45 * k:133 + 45 * k, :3] = (228, 197, 184)
            x[..., :3] = np.clip(x[..., :3] + rng.normal(0, .3, x.shape[:2])[..., None], 0, 255)
            Image.fromarray(x).save(pictures / f"{name}.png")
        (pictures / "broken.png").write_text("x")
        before = sorted(pictures.iterdir())
        with patch("builtins.print"):
            maker.main([str(pictures), "--out", str(self.root / "out"), "--resolution", "1024", "--workers", "1"])
        self.assertEqual(sorted(pictures.iterdir()), before)
        masks = read(self.root / "out")
        self.assertEqual([Path(p).name for p in masks], ["veins.png"])
        got = np.asarray(Image.open(*masks.values()))
        self.assertAlmostEqual((got > 127).mean(), 500 * 400 / (700 * 600), delta=.02)
        self.assertTrue(got[40, 37] == 255 and got[3, 3] == 0)
        self.assertTrue((self.root / "out" / "sheet.jpg").is_file())
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            maker.main([str(pictures), "--out", str(self.root / "out")])
        (self.root / "b").mkdir()
        (self.root / "b" / "broken.png").write_text("x")
        with patch("builtins.print"):
            self.assertEqual(maker.main([str(self.root / "b"), "--out", str(self.root / "none"), "--workers", "1"]), 1)


if __name__ == "__main__":
    unittest.main()
