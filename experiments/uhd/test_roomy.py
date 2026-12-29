"""CPU tests for --big-vram and --crop. Kernels and timings need a GPU."""
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import torch

import train
from rs_moss.ada import roomy
from rs_moss.ada.layout import layout
from rs_moss.policy import Unsupported
from rs_moss.background import loader
from rs_moss.window import Windows, content, positions

GiB = 1 << 30
FILES = [x for key in ("dit", "text-encoder", "vae", "dataset", "output") for x in ("--" + key, "x")]


class HeadTests(unittest.TestCase):
    def test_choices_fit(self):
        for sms in (142, 188):
            splits = (sms + 23) // 24
            for n in (600, 4110, 4300, 9400, 16500, 32414, 37000):
                nr = (n + 127) // 128 * 128
                for default in (1, 2, 4, 6):
                    for heads in roomy.head_choices(n, splits, sms, default):
                        self.assertEqual(24 % heads, 0)
                        self.assertNotEqual(heads, default)
                        self.assertLess(heads * nr * nr, 2**31)
                        self.assertLessEqual(heads * nr * nr * 2, roomy.scratch(n, splits, sms))

    def test_large_card(self):
        self.assertIn(8, roomy.head_choices(4300, 8, 188, 6))
        self.assertEqual(roomy.head_choices(16500, 8, 188, 1)[0], 2)
        # One head already fills the index range at 3072 x 3072.
        self.assertEqual(roomy.head_choices(37000, 8, 188, 1), [])
        self.assertEqual(roomy.scratch(37000, 8, 188), 0)

    def test_everything_stays_in_vram_below_3k(self):
        # 80 GiB free after the model and the weight copies.
        for n in (4300, 9400, 16500):
            self.assertEqual(layout(n, 80 * GiB - roomy.scratch(n, 8, 188), 0), (7, 0))
        self.assertIsNotNone(layout(37000, 80 * GiB, 32 * GiB))
        self.assertIsNone(layout(37000, 80 * GiB, 13 * GiB))

    def tune(self, timings, broken=()):
        clock = [0.0]
        good = [torch.ones(2, dtype=torch.bfloat16)] * 3

        def make(heads):
            heads = heads or 6

            def run(*inputs):
                clock[0] += timings[heads]
                return [x + 1 for x in good] if heads in broken else good

            run.heads = heads
            return run

        class Event:
            def __init__(self, enable_timing):
                pass

            def record(self):
                self.at = clock[0]

            def synchronize(self):
                pass

            def elapsed_time(self, end):
                return end.at - self.at

        hits = Counter()
        kernel = SimpleNamespace(splits=8)
        with (patch.object(torch.cuda, "Event", Event),
              patch("rs_moss.preflight.probe", lambda k, n, m, compare_variants: compare_variants((), good)),
              patch.dict("sys.modules", {"triton": SimpleNamespace(), "triton.errors": SimpleNamespace(TritonError=KeyError)})):
            return roomy.tune(kernel, 4300, make, 188, hits), hits

    def test_fastest_identical_group_wins(self):
        choices = roomy.head_choices(4300, 8, 188, 6)
        slow = dict.fromkeys(choices, 10.0)
        fast = choices[0]
        self.assertEqual(self.tune({6: 9.0, **slow})[0], 6)
        self.assertEqual(self.tune({6: 9.0, **slow, fast: 5.0})[0], fast)
        self.assertEqual(self.tune({6: 9.0, **slow, fast: 8.9})[0], 6)
        chosen, hits = self.tune({6: 9.0, **slow, fast: 5.0}, broken=(fast,))
        self.assertEqual(chosen, 6)
        self.assertIn(f"skipped_heads{fast}_4300", hits)


class WeightTests(unittest.TestCase):
    def test_swaps_are_served_from_the_copy(self):
        masters = {k: torch.randint(0, 256, (64,), dtype=torch.uint8) for k in (24, 25)}
        order = []
        stream = SimpleNamespace(wait_event=lambda e: order.append(e), record_event=lambda: "done")
        engine = SimpleNamespace(copy_stream=stream, _events={})
        weights = SimpleNamespace(engine=engine, old=None, off=SimpleNamespace(device="cpu", cpu_flat=masters))
        self.assertEqual(roomy.keep_weights(weights), 128)
        want = masters[25].clone()
        ring = torch.zeros(64, dtype=torch.uint8)
        with patch.object(torch.cuda, "stream", lambda s: nullcontext()):
            weights.old(25, ring, masters[25], "gate")
            self.assertTrue(torch.equal(ring, want))
            self.assertEqual((order, engine._events), (["gate"], {25: "done"}))
            with self.assertRaises(RuntimeError):
                weights.old(24, ring, masters[25])

    def test_mxfp8_bank(self):
        pair = [torch.arange(8, dtype=torch.uint8), torch.arange(8, 16, dtype=torch.uint8)]
        bank = SimpleNamespace(host={3: pair})
        self.assertEqual(roomy.keep_weights(SimpleNamespace(off=SimpleNamespace(device="cpu")), bank), 16)
        self.assertTrue(all(torch.equal(a, b) and a is not b for a, b in zip(bank.host[3], pair)))


class WindowTests(unittest.TestCase):
    def test_window_matches_latents_and_positions(self):
        class Rope(torch.nn.Module):
            def forward(self, height, width, text_length, text_lens):
                h, w = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
                image = torch.stack((h, w), -1).flatten(0, 1)
                return torch.cat((image, torch.full((text_length, 2), -1)))[None]

        rope, seen = Rope(), set()
        windows = Windows(16 * 16, 0.75)
        torch.manual_seed(1)
        whole = 0
        with windows.attach(rope):
            for _ in range(3000):
                height, width = 24, 40
                h, w = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
                latents = torch.stack((h, w))[None]
                out = windows.pick(latents)
                got = rope(*out.shape[-2:], 5, None)
                self.assertTrue(torch.equal(got[0, :-5].T.unflatten(1, out.shape[-2:]), out[0]))
                self.assertTrue((got[0, -5:] == -1).all())
                if out.shape == latents.shape:
                    whole += 1
                else:
                    self.assertEqual(out.shape[-2:], (16, 16))
                    seen.add((out[0, 0, 0, 0].item(), out[0, 1, 0, 0].item()))
                # Sampling images between steps must not reuse the last window.
                self.assertEqual(rope(3, 4, 1, None).shape[1], 13)
        self.assertTrue(650 < whole < 850)
        self.assertEqual({y for y, _ in seen}, set(range(9)))
        self.assertEqual({x for _, x in seen}, set(range(25)))
        self.assertNotIn("forward", vars(rope))

    def test_small_images_stay_whole(self):
        windows = Windows(2048, 1.0)
        state = torch.get_rng_state()
        latents = torch.zeros(1, 1, 64, 64)
        self.assertIs(windows.pick(latents), latents)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        # Only the long side of a narrow bucket is cut.
        self.assertEqual(windows.pick(torch.zeros(1, 1, 96, 384)).shape[-2:], (96, 128))

    def test_empty_areas_are_avoided(self):
        # A drawing in one corner of a flat background, with slight noise on the background.
        torch.manual_seed(0)
        latents = 0.01 * torch.randn(1, 8, 48, 48)
        latents[..., 26:46, 4:24] += torch.randn(1, 8, 20, 20)
        windows = Windows(24 * 16, 1.0)
        for _ in range(200):
            windows.pick(latents)
            _, _, top, left, h, w = windows.window
            rows = max(0, min(top + h, 46) - max(top, 26))
            columns = max(0, min(left + w, 24) - max(left, 4))
            self.assertGreaterEqual(rows * columns, 0.45 * 400)

    def test_transparency_mask(self):
        # Hidden colours under transparent pixels have detail but must not attract windows.
        torch.manual_seed(0)
        latents = torch.randn(1, 8, 48, 48)
        mask = torch.zeros(1, 768, 768)
        mask[:, :320] = 1
        windows = Windows(24 * 16, 1.0)
        tops = set()
        for _ in range(100):
            windows.batch = batch = {"alpha_masks": mask}
            windows.pick(latents)
            _, _, top, left, h, w = windows.window
            tops.add(top)
            self.assertTrue(torch.equal(batch["alpha_masks"], mask[:, top * 16:(top + h) * 16, left * 16:(left + w) * 16]))
        self.assertLessEqual(max(tops), 10)
        self.assertGreater(len(tops), 3)

    def test_flat_image(self):
        active = content(torch.zeros(1, 4, 40, 40))
        self.assertEqual(len(positions(active, 16, 16)), 25 * 25)

    def test_background(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.png"
            image = Image.new("RGBA", (4, 2), (0, 0, 0, 0))
            image.putpixel((0, 0), (255, 0, 0, 255))
            image.putpixel((1, 0), (0, 0, 0, 128))
            image.save(path)
            load = loader(None, "white")
            self.assertEqual(load(path)[0, :3].tolist(), [[255, 0, 0], [127, 127, 127], [255, 255, 255]])
            masked = load(path, True)
            self.assertEqual(masked[0, :3].tolist(), [[255, 0, 0, 255], [127, 127, 127, 128], [255, 255, 255, 0]])
            Image.new("RGB", (4, 2)).save(path)
            self.assertEqual(loader(lambda *a: "plain", "white")(path), "plain")

    def test_rank_512_memory(self):
        # Free VRAM on a 96 GB card after the model, weight copies, LoRA and optimizer.
        for rank, free in ((32, 83), (128, 77), (256, 70), (512, 56)):
            self.assertIsNotNone(layout(37000, free * GiB, roomy.host_budget(rank) << 20))
        self.assertIsNone(layout(37000, 56 * GiB, 48 * GiB))

    def test_wrong_size_is_refused(self):
        windows, rope = Windows(256, 1.0), torch.nn.Identity()
        with windows.attach(rope):
            windows.pick(torch.zeros(1, 1, 32, 32))
            with self.assertRaises(ValueError):
                rope.forward(32, 32, 1, None)


class OptionTests(unittest.TestCase):
    def test_options(self):
        a = train.options([*FILES, "--mode", "boost", "--blackwell", "--big-vram", "--crop", "2048"])
        self.assertEqual((a.big_vram, a.crop, a.crop_rate), (True, 2048, 0.75))
        a = train.options([*FILES, "--mode", "stock"])
        self.assertEqual((a.big_vram, a.crop), (False, None))
        for bad in (["--mode", "boost", "--big-vram"], ["--mode", "stock", "--crop", "2047"],
                    ["--mode", "stock", "--crop", "128"], ["--mode", "stock", "--crop", "2048", "--crop-rate", "0"],
                    ["--mode", "stock", "--crop", "2048", "--crop-rate", "1.5"], ["--mode", "stock", "--background", "whitish"]):
            with self.subTest(bad), self.assertRaises(SystemExit), patch("sys.stderr"):
                train.options([*FILES, *bad])


if __name__ == "__main__":
    unittest.main()
