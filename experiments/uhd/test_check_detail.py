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

    def test_faint_vein_with_the_tint_of_the_real_sample(self):
        # 2 levels deep in red and 1.44 in blue, as measured on the owner's sample. The old fixed tint limit lost it.
        picture = np.clip(np.rint(skin() - VEIN * [2, 1.7, 1.44]), 0, 255).astype(np.uint8)
        clean, found = cd.twin(picture, [(0, 0, 400, 400)])
        self.assertGreater(found["pixels"], 200)
        removed, true = picture.astype(np.float32) - clean, -VEIN * [2, 1.7, 1.44]
        self.assertGreater((removed * true).sum() / (true * true).sum(), .8)  # Most of the line, not 60% of it.
        self.assertGreater(found["share"], 0)
        with self.assertRaisesRegex(ValueError, "No faint lines"):
            cd.twin(picture, [(0, 0, 400, 400)], faintest=5)

    def test_place(self):
        # 4000x3000 to a 2000x1520 bucket: resized to 2027x1520, then 13 columns cut on the left.
        l, t, r, b = cd.place([(1000, 600, 1990, 1200)], (4000, 3000), (2000, 1520), (2027, 1520))[0]
        self.assertEqual((l, t, r, b), (494, 304, 995, 608))
        with self.assertRaises(ValueError):
            cd.place([(0, 0, 40, 40)], (4000, 3000), (2000, 1520), (2027, 1520))
        # A picture within the area is only cut, never resized.
        self.assertEqual(cd.place([(100, 100, 300, 300)], (1000, 1010), (992, 1008), (1000, 1010)), [(96, 99, 296, 299)])

    def test_fit_is_the_trainers_choice(self):
        self.assertEqual(cd.fit((2738, 2915), 3072), ((2736, 2912), (2738, 2915)))
        self.assertEqual(cd.fit((15344, 15704), 3072), ((3024, 3088), (3024, 3095)))
        self.assertEqual(cd.fit((15344, 15704), 2560), ((2512, 2576), (2517, 2576)))
        stock = cd.RUNTIME / "stock"
        if not (stock / "library/dataset.py").exists():
            self.skipTest("Run bootstrap.py first")
        sys.path.insert(0, str(stock.resolve()))
        self.addCleanup(sys.path.remove, str(stock.resolve()))
        from library.dataset import BucketManager
        rng = np.random.default_rng(0)
        for resolution in (2560, 3072):
            manager = BucketManager(True, (resolution, resolution), None, None, 16)
            for w, h in rng.integers(1500, 16000, (3000, 2)).tolist():
                size, resized, _ = manager.select_bucket(w, h)
                self.assertEqual(cd.fit((w, h), resolution), (size, resized), (w, h))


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
        rows = cd.summary(base.tolist(), (base + .3 + torch.randn(base.shape, generator=rng) * .02).tolist())
        self.assertTrue(all(r["drawn"]["low"] > .25 for r in rows))
        self.assertIn("분명히 더 그립니다", cd.report(rows, cd.SIGMAS, 10))
        same = cd.summary(base.tolist(), base.tolist())
        self.assertIn("더 그리지 않습니다", cd.report(same, cd.SIGMAS, 10))
        mixed = cd.summary(base.tolist(), (base + torch.randn((10, 1, 1, 1), generator=rng)).tolist())
        self.assertIn("뚜렷하지 않습니다", cd.report(mixed, cd.SIGMAS, 10))
        self.assertIn("8장 이상", cd.report(rows, cd.SIGMAS, 3))
        self.assertIn("--count", cd.report(rows, cd.SIGMAS, 10))
        # 8 pictures: the interval is Student's, 2.365 standard errors wide on each side.
        gain = torch.randn((8, 1, 1, 3), generator=rng, dtype=torch.float64)
        one = cd.summary(torch.zeros(8, 1, 1, 3).tolist(), gain.tolist())[0]["drawn"]
        self.assertAlmostEqual((one["high"] - one["low"]) / 2, 2.3646 * gain[:, 0, 0, 2].std().item() / 8 ** .5, places=3)
        alone = cd.summary(base[:1].tolist(), (base[:1] + .3).tolist())
        self.assertIn("뚜렷하지 않습니다", cd.report(alone, cd.SIGMAS, 1))

    def test_smoother_skin_is_not_a_line(self):
        rng = torch.Generator().manual_seed(4)
        smoother = self.bare + .3 * self.line + .2 * torch.randn(self.bare.shape, generator=rng)
        model = lambda noisy, t, text, mask: (noisy - smoother) / (t / 1000)
        counted = cd.measure(model, self.real, self.bare, None, [.7], 1, 3)[0][0][1]
        self.assertGreater(abs(counted), .1)
        left_out = cd.measure(model, self.real, self.bare, None, [.7], 1, 3, [smoother])[0][0][1]
        self.assertAlmostEqual(left_out, 0, places=6)
        # Neither is a prediction that keeps less of the twin, as every model does at high noise.
        weaker = lambda noisy, t, text, mask: (noisy - .6 * self.bare) / (t / 1000)
        self.assertAlmostEqual(cd.measure(weaker, self.real, self.bare, None, [.7], 1, 3)[0][0][1], 0, places=6)
        # The line itself still counts in full.
        always = lambda noisy, t, text, mask: (noisy - self.real) / (t / 1000)
        self.assertAlmostEqual(cd.measure(always, self.real, self.bare, None, [.7], 1, 3, [smoother])[0][0][1], 1, places=6)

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
        # The hooks give what the trainer's own LoRA modules give (alpha 2 on rank 4 here).
        step = torch.tensor([700.])
        with torch.no_grad():
            self.assertTrue(torch.allclose(model(real, step, text, None), other(real, step, text, None), atol=1e-5))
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
            sizes, text = cd.caches(picture)
            self.assertEqual(sorted(sizes), [(2560, 2560), (3072, 3072)])
            self.assertEqual(sizes[(3072, 3072)][1], "latents_384x384")
            # A 9000x9000 picture is trained at 2560x2560 and 3072x3072. The largest cached one is measured.
            self.assertEqual(cd.trained((9000, 9000), sizes, [2560, 3072]), ((3072, 3072), (3072, 3072)))
            self.assertEqual(cd.trained((9000, 9000), {(2560, 2560): None}, [2560, 3072])[0], (2560, 2560))
            with self.assertRaisesRegex(ValueError, "fit none"):
                cd.trained((9000, 5000), sizes, [2560, 3072])
            latent = torch.zeros(1, 1, 384, 384)
            self.assertEqual(cd.same_as_cache(latent, *sizes[(3072, 3072)]), 0)
            with self.assertRaisesRegex(ValueError, "not what was trained"):
                cd.same_as_cache(latent + 1, *sizes[(3072, 3072)])
            with self.assertRaisesRegex(ValueError, "cache is"):
                cd.same_as_cache(latent[..., :8], *sizes[(3072, 3072)])
            self.assertEqual(cd.caption(text).shape, (1, 4, 4))
            self.assertTrue((cd.caption(text) == 1).all())
            table = folder / "boxes.json"
            for bad in ({}, {str(picture): []}, {str(picture): [[5, 0, 1, 9]]}, {"missing.png": [[0, 0, 9, 9]]}):
                table.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    cd.read_boxes(table)
            table.write_text(json.dumps({str(picture): [[0, 0, 90, 90]]}))
            self.assertEqual(list(cd.read_boxes(table)), [str(picture)])


class Count(unittest.TestCase):
    def test_count_needs_no_caches(self):
        stock = cd.RUNTIME / "stock"
        if not (stock / "library/caching.py").exists():
            self.skipTest("Run bootstrap.py first")
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            veined = np.clip(np.rint(skin() - VEIN * [3, 2.5, 2.1]), 0, 255).astype(np.uint8)
            cv2.imwrite(str(folder / "veined.png"), veined[..., ::-1])
            cv2.imwrite(str(folder / "plain.png"), np.rint(skin()).astype(np.uint8)[..., ::-1])
            (folder / "b.json").write_text(json.dumps({str(folder / n): [[0, 0, 400, 400]] for n in ("veined.png", "plain.png")}))
            cd.main(["--boxes", str(folder / "b.json"), "--out", str(folder / "out"), "--count"])
            veined, plain = json.loads((folder / "out/count.json").read_text())
            self.assertGreater(veined["share"], .002)
            self.assertEqual(plain["share"], 0)


if __name__ == "__main__":
    unittest.main()
