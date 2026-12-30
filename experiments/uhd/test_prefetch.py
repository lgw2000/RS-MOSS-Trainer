"""CPU tests for rs_moss/prefetch.py. Real sd-scripts datasets and cache files with a stand-in for the VAE."""
import argparse
import contextlib
import hashlib
import io
import multiprocessing
import os
from pathlib import Path
import random
import re
import signal
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from bootstrap import RUNTIME
from rs_moss import background, prefetch

FOLDERS = ("plain", "masked", "flipped")
CONFIG = """
[general]
caption_extension = ".txt"
enable_bucket = true
bucket_no_upscale = true
bucket_reso_steps = 16
"""


class Vae:
    """Like the FLUX.2 encoder: 32 channels at 1/8, no gradients. Remembers what it was given."""
    device, dtype = torch.device("cpu"), torch.float32

    def __init__(self):
        self.seen, self.hook = [], lambda: None

    def encode(self, x):
        self.seen.append((tuple(x.shape), hashlib.sha256(x.numpy().tobytes()).hexdigest()))
        self.hook()
        x = torch.nn.functional.pixel_unshuffle(x, 8)
        return x[:, :32] - 0.5 * x[:, 32:64] * x[:, 64:96]


@unittest.skipUnless((RUNTIME / "revision").is_file(), "needs bootstrap.py")
class CacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(patch.object(sys, "path", [str(RUNTIME / "stock"), *sys.path]))
        from library import caching, config_util, dataset, strategy_moss_image, utils
        cls.caching, cls.config, cls.dataset, cls.utils = caching, config_util, dataset, utils
        cls.moss = strategy_moss_image

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ, MOSS_PREFETCH="2"))
        self.enterContext(patch.object(prefetch, "RESERVE", 0))  # Small test machines have less.
        self.enterContext(patch.object(prefetch, "cpus", return_value=4))

    def draw(self, folder, names=None):
        folder.mkdir(parents=True)
        rng = np.random.default_rng(7)
        for name, mode, size in (("clear", "RGBA", (400, 300)), ("opaque", "RGB", (500, 333)), ("solid", "RGBA", (301, 407)),
                                 ("small", "RGBA", (97, 131)), ("exact", "RGB", (256, 256)), ("wide", "RGBA", (901, 143)),
                                 ("tall", "RGB", (77, 640)), ("gray", "LA", (320, 200)), ("colours", "P", (333, 222))):
            if names and name not in names:
                continue
            data = rng.integers(0, 256, (size[1], size[0], 4), dtype=np.uint8)
            if name == "solid":
                data[..., 3] = 255
            image, extra = Image.fromarray(data), {}
            if mode == "P":
                image, extra = image.convert("RGB").quantize(16), dict(transparency=3)
            image.convert(mode).save(folder / f"{name}.png", **extra)
            (folder / f"{name}.txt").write_text(name)

    def data(self, home, folders=FOLDERS, sizes=(256, 384)):
        text = CONFIG + "".join(f"[[datasets]]\nresolution = {size}\n" + "".join(
            f'[[datasets.subsets]]\nimage_dir = "{home / f}"\nnum_repeats = 1\n'
            f'alpha_mask = {str(f == "masked").lower()}\nflip_aug = {str(f == "flipped").lower()}\n' for f in folders) for size in sizes)
        import tomllib
        sanitizer = self.config.ConfigSanitizer(True, True, False, True)
        blueprint = self.config.BlueprintGenerator(sanitizer).generate(tomllib.loads(text), argparse.Namespace())
        return self.config.generate_dataset_group_by_blueprint(blueprint.dataset_group)[0]

    def cache(self, group, colour=None, ahead=True, vae=None):
        """What train.py does. Returns the VAE and the printed text."""
        vae, out = vae or Vae(), io.StringIO()
        strategy = self.moss.MossImageLatentsCachingStrategy(True, 1, False)
        accelerator = SimpleNamespace(num_processes=1, process_index=0, device=vae.device, wait_for_everyone=lambda: None)
        with (contextlib.ExitStack() as stack, contextlib.redirect_stdout(out), torch.no_grad(),
              patch.object(self.moss.LatentsCachingStrategy, "_strategy", strategy)):
            if colour:
                background.install(stack, colour)
            if ahead:
                prefetch.install(stack, colour)
            try:
                group.new_cache_latents(vae, accelerator)
            finally:
                self.text = out.getvalue()
                self.assertFalse(multiprocessing.active_children())
        return vae

    def files(self, home):
        return {str(p.relative_to(home)): p.read_bytes() for p in sorted(home.rglob("*.npz"))}

    def compare(self, colour, sizes):
        for name in ("old", "new"):
            for folder in FOLDERS:
                self.draw(self.root / name / folder)
        old = self.cache(self.data(self.root / "old", sizes=sizes), colour, ahead=False)
        states = random.getstate(), torch.get_rng_state(), np.random.get_state()[1].tolist()
        group = self.data(self.root / "new", sizes=sizes)
        new = self.cache(group, colour)
        self.assertEqual((random.getstate(), np.random.get_state()[1].tolist()), (states[0], states[2]))
        self.assertTrue(torch.equal(torch.get_rng_state(), states[1]))
        self.assertEqual(new.seen, old.seen)
        self.assertGreaterEqual(len(new.seen), 9 + 9 + 18)
        self.assertEqual(self.files(self.root / "new"), self.files(self.root / "old"))
        self.assertEqual(len(self.files(self.root / "new")), 27)
        found = [int(n) for n in re.findall(r"Prefetch: (\d+) images, 2 workers", self.text)]
        self.assertEqual((found[0], len(found)), (27, len(sizes)))  # None went the old way.
        self.assertTrue(all(i.image is None for d in group.datasets for i in d.image_data.values()))

    def test_same_files(self):
        self.compare(None, [256])

    def test_same_files_on_a_colour(self):
        self.compare("#fe8001", [256, 384])

    def test_existing_caches(self):
        for name in ("old", "new"):
            self.draw(self.root / name / "plain")
        # One resolution first. Files then exist, but lack the other resolution.
        for name in ("old", "new"):
            self.cache(self.data(self.root / name, ["plain"], [256]), ahead=False)
            for path in (self.root / name).rglob("wide*.npz"):
                path.unlink()
        group = self.data(self.root / "new", ["plain"])
        for path in (self.root / "new").rglob("small.png"):  # Never enlarged, so both resolutions share its cache.
            path.write_bytes(b"must not be opened")
        old, new = self.cache(self.data(self.root / "old", ["plain"]), ahead=False), self.cache(group)
        self.assertEqual(new.seen, old.seen)
        self.assertEqual(self.files(self.root / "new"), self.files(self.root / "old"))
        self.assertIn("Prefetch: 1 images", self.text)

        for path in (self.root / "new").rglob("*.png"):
            path.write_bytes(b"must not be opened")
        with patch.object(prefetch, "ProcessPoolExecutor", side_effect=AssertionError("nothing to do")):
            self.assertEqual(self.cache(group_again(group)).seen, [])

    def test_bad_image(self):
        """The same error as before, after the same files, and with the name of the image."""
        for name in ("old", "new"):
            self.draw(self.root / name / "plain")
            path = self.root / name / "plain/opaque.png"
            path.write_bytes(path.read_bytes()[:5000])
        errors = []
        for name, ahead in (("old", False), ("new", True)):
            vae = Vae()
            with self.assertRaises(OSError) as caught, self.assertLogs("library.utils", "ERROR") as logs:
                self.cache(self.data(self.root / name, ["plain"]), ahead=ahead, vae=vae)
            self.assertIn("opaque.png", logs.output[0])
            errors.append((type(caught.exception), str(caught.exception), vae.seen))
        self.assertEqual(*errors)
        self.assertIn("opaque.png", self.text)
        self.assertEqual(self.files(self.root / "new"), self.files(self.root / "old"))

    def lose_worker(self, when):
        """Kill workers in the middle of a dataset. Returns how many images were prefetched and opened here."""
        for name in ("old", "new"):
            self.draw(self.root / name / "plain")
        made, real = [], prefetch.Ahead

        def ahead(*args):
            made.append(real(*args))
            return made[-1]

        def kill():
            if len(vae.seen) == 2 and when != "sending":
                if when == "idle":
                    prefetch.wait([j.future for j in made[0].jobs])
                for child in multiprocessing.active_children():
                    child.kill()
                    child.join()

        def late(*_):
            raise TimeoutError("hangs")

        old, vae = self.cache(self.data(self.root / "old", ["plain"], [256]), ahead=False), Vae()
        vae.hook = kill
        self.addCleanup(signal.signal, signal.SIGALRM, signal.signal(signal.SIGALRM, late))
        self.addCleanup(signal.alarm, 0)
        signal.alarm(300)
        with patch.object(prefetch, "Ahead", ahead):
            self.cache(self.data(self.root / "new", ["plain"], [256]), vae=vae)
        self.assertEqual(vae.seen, old.seen)
        self.assertEqual(self.files(self.root / "new"), self.files(self.root / "old"))
        self.assertIn("lost a worker, going on with 1", self.text)
        self.assertEqual(made[0].done + made[0].here, 9)
        return made[0].done, made[0].here

    def test_lost_busy_worker(self):
        done, here = self.lose_worker("busy")
        self.assertLessEqual(here, 4, self.text)  # Only what was queued. The rest is prefetched again.

    def test_lost_idle_worker(self):
        self.assertEqual(self.lose_worker("idle"), (9, 0), self.text)

    def test_worker_lost_while_sending(self):
        """The pool alone would wait for the rest of the image forever."""
        self.enterContext(patch.dict(os.environ, DIED=str(self.root / "died")))
        with patch.object(prefetch, "start", dies_sending):
            done, here = self.lose_worker("sending")
        self.assertTrue((self.root / "died").exists())
        self.assertTrue(1 <= here <= 4, self.text)

    def test_worker(self):
        for colour, module in (("white", "rs_moss.background"), (None, "library.utils")):
            with prefetch.ProcessPoolExecutor(1, multiprocessing.get_context("spawn"), prefetch.start, (colour, None)) as pool:
                self.assertEqual(pool.submit(state).result(), (None, False, False, module, module))

    def test_memory_limit(self):
        """Without room for two images, one is prepared at a time. The next starts when the last is used."""
        self.draw(self.root / "plain")
        group = self.data(self.root, ["plain"], [256])
        jobs = []
        fill = prefetch.Ahead.fill

        def counted(ahead):
            fill(ahead)
            jobs.append(len(ahead.jobs))

        with patch.object(prefetch, "limits", return_value=(2, 1)), patch.object(prefetch.Ahead, "fill", counted):
            self.cache(group)
        self.assertEqual((max(jobs), jobs[0], jobs[-1]), (1, 1, 0))
        self.assertIn("Prefetch: 9 images", self.text)


def dies_sending(*setup):
    prefetch.start(*setup)
    from multiprocessing.connection import Connection
    send = Connection._send

    def half(self, data, *args):
        if len(data) > 100000:
            with contextlib.suppress(FileExistsError):
                Path(os.environ["DIED"]).touch(exist_ok=False)
                os.write(self._handle, data[:1000])
                os.kill(os.getpid(), signal.SIGKILL)
        return send(self, data, *args)

    Connection._send = half


def state():
    from library import caching, utils
    return Image.MAX_IMAGE_PIXELS, torch.cuda.is_initialized(), torch.cuda.is_available(), caching.load_image.__module__, utils.load_image.__module__


def group_again(group):
    """A new run starts without the paths that the last one found."""
    for dataset in group.datasets:
        for info in dataset.image_data.values():
            info.latents_npz = None
    return group


class LimitTests(unittest.TestCase):
    def test_limits(self):
        gib = 1 << 30
        for mean, count, room, workers, images in (
                (241e6, 16, 120 * gib, 15, 18), (241e6, 64, 120 * gib, 18, 18), (81e6, 9, 120 * gib, 8, 58),
                (241e6, 16, 20 * gib, 1, 1), (241e6, 16, 4 * gib, 1, 0), (81e6, 1, 120 * gib, 1, 61)):
            with self.subTest(mean=mean, count=count, room=room):
                got, pixels = prefetch.limits(mean, count, room)
                self.assertEqual(got, workers)
                self.assertAlmostEqual(pixels / mean, images, delta=1.5)
                self.assertLessEqual(pixels * prefetch.PIXEL + got * prefetch.WORKER, max(room - prefetch.RESERVE, prefetch.WORKER))

    def test_cpus(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        with patch.object(os, "sched_getaffinity", return_value=range(64)):
            self.assertEqual(prefetch.cpus(root), 64)
            (root / "cpu").mkdir()
            (root / "cpu/cpu.cfs_quota_us").write_text("-1\n")
            (root / "cpu/cpu.cfs_period_us").write_text("100000\n")
            self.assertEqual(prefetch.cpus(root), 64)
            (root / "cpu/cpu.cfs_quota_us").write_text("850000\n")
            self.assertEqual(prefetch.cpus(root), 8)
            for text, count in (("max 100000", 64), ("1600000 100000", 16), ("50000 100000", 1)):
                (root / "cpu.max").write_text(text)
                self.assertEqual(prefetch.cpus(root), count)


if __name__ == "__main__":
    unittest.main()
