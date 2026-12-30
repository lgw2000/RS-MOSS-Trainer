"""Run with python -B -m unittest test_check_detail. No GPU or model weights required."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
import torch

import check_detail as cd


def skin(size=400):
    x = np.zeros((size, size, 3), np.float32) + np.float32([240, 214, 205])
    return x + np.linspace(-6, 6, size, dtype=np.float32)[None, :, None]


def draw(points, width, size=400):
    line = np.zeros((size, size), np.float32)
    cv2.polylines(line, [np.int32(points)], False, 1.0, width, cv2.LINE_AA)
    return cv2.GaussianBlur(line, (0, 0), 1)[..., None]


VEIN = draw([(60, 80), (120, 150), (150, 240), (230, 330)], 3)
SPARKLE = draw([(300, 60), (340, 120), (300, 180)], 3)
HAIR = draw([(300, 220), (380, 390)], 4)


class Lines(unittest.TestCase):
    def test_only_the_vein_is_removed(self):
        plain = skin()
        picture = plain - VEIN * [6, 3, 1] - SPARKLE * [1, 3, 8] - HAIR * [150, 120, 90]
        picture = np.clip(np.rint(picture), 0, 255).astype(np.uint8)
        clean, found = cd.twin(picture, [(0, 0, 400, 400)])
        self.assertGreater(found["pixels"], 200)
        removed = picture.astype(np.float32) - clean
        on, off = VEIN[..., 0] > .5, (cv2.dilate(VEIN[..., 0], np.ones((9, 9))) < .01)
        self.assertLess(removed[on][:, 0].mean(), -2)  # About half of the 6 levels or more.
        self.assertLess(np.abs(removed[off]).max(), 1.01)
        self.assertEqual(np.abs(removed[(HAIR + SPARKLE)[..., 0] > .1]).max(), 0)

    def test_boxes_limit_the_search(self):
        picture = np.rint(skin() - VEIN * [6, 3, 1]).astype(np.uint8)
        clean, _ = cd.twin(picture, [(40, 60, 140, 200)])
        self.assertTrue((clean[210:] == picture[210:]).all())
        with self.assertRaisesRegex(ValueError, "No faint lines"):
            cd.twin(picture, [(300, 20, 390, 120)])

    def test_place(self):
        # 4000x3000 to a 2000x1520 bucket: scaled by 1.52/3, then 13 columns cut on each side.
        l, t, r, b = cd.place([(1000, 600, 2000, 1200)], (4000, 3000), (2000, 1520))[0]
        self.assertEqual((l, t, r, b), (493, 304, 1000, 608))
        with self.assertRaises(ValueError):
            cd.place([(0, 0, 40, 40)], (4000, 3000), (2000, 1520))


class Measure(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(1)
        self.bare = torch.randn(1, 8, 12, 12, generator=rng)
        self.line = torch.zeros_like(self.bare)
        self.line[..., 4:7, 3:9] = .5 * torch.rand((1, 8, 3, 6), generator=rng)
        self.real = self.bare + self.line

    def run_with(self, clean):
        """A model that predicts this clean picture."""
        def model(noisy, t, text, mask):
            return (noisy - clean(noisy)) / (t / 1000)
        return torch.tensor(cd.measure(model, self.real, self.bare, None, [.5, .8], 2, 3)).mean(1)

    def test_known_models(self):
        always, never = self.run_with(lambda x: self.real), self.run_with(lambda x: self.bare)
        for got, want in ((always, [0, 1, 1]), (never, [0, 0, 0])):
            for row in got.tolist():
                for a, b in zip(row, want, strict=True):
                    self.assertAlmostEqual(a, b, places=4)
        # A wrong skin tone is not a line.
        tone = self.run_with(lambda x: self.bare + torch.linspace(-1, 1, 8).view(1, 8, 1, 1))
        self.assertLess(tone.abs().max().item(), 1e-4)
        # The noisy pictures differ by (1 - sigma) of the line and by nothing else.
        passed = self.run_with(lambda x: x)
        self.assertAlmostEqual(passed[0, 0].item(), .5, places=4)
        self.assertAlmostEqual(passed[1, 0].item(), .2, places=4)

    def test_summary_and_report(self):
        rng = torch.Generator().manual_seed(2)
        base = torch.rand((10, 5, 2, 3), generator=rng) * .2
        rows = cd.summary(base.tolist(), (base + .3 + torch.randn(base.shape, generator=rng) * .02).tolist(), 500)
        self.assertTrue(all(r["drawn"]["low"] > .25 for r in rows))
        self.assertIn("분명히 더 그립니다", cd.report(rows, cd.SIGMAS, 10))
        same = cd.summary(base.tolist(), base.tolist(), 500)
        self.assertIn("더 그리지 않습니다", cd.report(same, cd.SIGMAS, 10))
        mixed = cd.summary(base.tolist(), (base + torch.randn((10, 1, 1, 1), generator=rng)).tolist(), 500)
        self.assertIn("뚜렷하지 않습니다", cd.report(mixed, cd.SIGMAS, 10))
        self.assertIn("8장 이상", cd.report(rows, cd.SIGMAS, 3))

    def test_moss_and_its_lora(self):
        stock = cd.RUNTIME / "stock"
        if not (stock / "library/moss_image_models.py").exists():
            self.skipTest("Run bootstrap.py first")
        for folder in (stock.resolve(), Path(cd.__file__).resolve().parents[2] / "finetune"):
            sys.path.insert(0, str(folder))
            self.addCleanup(sys.path.remove, str(folder))
        from library.moss_image_models import MossImage
        from networks import lora_generic
        from paired_eval import add_lora
        torch.manual_seed(2)
        model = MossImage(dim=64, num_heads=2, num_layers=2, text_dim=32, ffn_dim=128, split_attn=False).eval()
        bare = torch.randn(1, 128, 6, 6)
        real = bare + .1 * torch.randn_like(bare)
        text = torch.randn(1, 5, 32)
        base = cd.measure(model, real, bare, text, [.7], 1, 5)
        self.assertEqual(base, cd.measure(model, real, bare, text, [.7], 1, 5))
        other = copy.deepcopy(model)
        network = lora_generic.create_network(1., 4, 2., None, None, other)
        network.apply_to(None, other, False, True)
        for lora in network.unet_loras:
            torch.nn.init.normal_(lora.lora_up.weight, std=.1)
        for handle in add_lora(model, network.state_dict()):
            self.addCleanup(handle.remove)
        self.assertNotEqual(base, cd.measure(model, real, bare, text, [.7], 1, 5))


class Files(unittest.TestCase):
    def test_caches_and_boxes(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            picture = folder / "a[1]_068001_dating_0.png"
            other = folder / "a[1]_068001_dating_0_1.png"
            for p in (picture, other):
                p.write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "No training caches"):
                cd.caches(picture)
            for stem, side in ((picture.stem, 320), (picture.stem, 384), (other.stem, 512)):
                np.savez(folder / f"{stem}_9000x{side:04d}_mosstilev1t1280o192.npz", **{f"latents_{side}x{side}": np.zeros((1, side, side), "f4")})
            np.savez(folder / f"{picture.stem}_moss_te.npz", prompt_embeds_0=np.full((6, 4), 0x3f80, "u2"),
                     attn_mask_0=np.int32([1, 1, 1, 1, 0, 0]), num_candidates=1)
            size, text = cd.caches(picture)
            self.assertEqual(size, (3072, 3072))
            self.assertEqual(cd.caption(text).shape, (1, 4, 4))
            self.assertTrue((cd.caption(text) == 1).all())
            table = folder / "boxes.json"
            for bad in ({}, {str(picture): []}, {str(picture): [[5, 0, 1, 9]]}, {"missing.png": [[0, 0, 9, 9]]}):
                table.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    cd.read_boxes(table)
            table.write_text(json.dumps({str(picture): [[0, 0, 90, 90]]}))
            self.assertEqual(list(cd.read_boxes(table)), [str(picture)])


if __name__ == "__main__":
    unittest.main()
